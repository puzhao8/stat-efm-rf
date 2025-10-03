# fused_label: https://code.earthengine.google.com/3f6bf7ace36115f827d78c21270ee483

#%%
import ee
import geemap
import dask
import dask.dataframe as dd
from shapely import wkt

import pandas as pd
from pathlib import Path
from retry import retry
from requests.exceptions import HTTPError 
import logging
from typing import Dict, Any, Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

ee.Initialize()


# FAO = ee.FeatureCollection("FAO/GAUL_SIMPLIFIED_500m/2015/level0")
# country = FAO.filter(ee.Filter.eq("ADM0_NAME", "Colombia"))

""" Sample time series over a given point """
# point = ee.Geometry.Point([-72.19594365263514, 4.556298580150745])

def fc_to_gdf(fc):
    try:
        df = geemap.ee_to_gdf(fc)
        return df
    except Exception as e:
        print("----> ", e)
        if str(e) == "User memory limit exceeded.": return 
        else: return geemap.ee_to_gdf(fc)
        # return 


def add_homogeneity(pt: ee.Feature) -> ee.Feature:
    """
    Calculate homogeneity score for a point by analyzing surrounding pixels.
    
    Args:
        pt (ee.Feature): Earth Engine feature containing point geometry and properties
        
    Returns:
        ee.Feature: Feature with added homogeneity score, or original feature if calculation fails
    """
    try:
        # Create a 100m buffer around the point and get its bounds
        buffer = pt.buffer(100).bounds()
        
        # Get the class ID from the point properties
        class_id = ee.Number(pt.get('ccdc_dl'))
        
        # Create a mask for pixels matching the class ID
        class_masked = stacked.select('ccdc_dl').eq(class_id)
        
        # Calculate statistics within the buffer
        stats = class_masked.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=buffer.geometry(),
            scale=10,
            maxPixels=1e9,
            bestEffort=True,
            tileScale=8
        )
        
        return ee.Feature(pt).set({
            'homogeneity': ee.Number(stats.get('ccdc_dl')),
        })
    except Exception as e:
        logger.warning(f"Skipping homogeneity calculation due to error: {str(e)}")
        return pt  # Return original feature without homogeneity


@retry(HTTPError, tries=10, delay=2, max_delay=60)
def sample_location(row: pd.Series) -> pd.DataFrame:
    """
    Sample Earth Engine data for a given location.
    
    Args:
        row (pd.Series): Row containing location data (longitude, latitude, etc.)
        
    Returns:
        pd.DataFrame: DataFrame containing sampled data and homogeneity score, or empty DataFrame if sampling fails
    """
    try:
        point = ee.Geometry.Point([row.longitude, row.latitude])
        
        # Sample the stacked data
        fc = stacked.sample(
            region=point, 
            scale=10, 
            numPixels=1, 
            tileScale=4, 
            geometries=True,
            dropNulls=False,
        )
        
        # Add metadata to the feature collection
        fc = fc.map(lambda x: x.set({
            'idx': row.Index,
            # 'longitude': ee.Number(row.longitude),
            # 'latitude': ee.Number(row.latitude),
            # 'fused_label': ee.Number(row.fused_label)
        }))
        
        # Add homogeneity score (will skip if it fails)
        fc = fc.map(add_homogeneity)
        
        if fc.size().getInfo() == 0:
            logger.warning(f"No data found for point at index {row.Index}")
            return pd.DataFrame([])
            
        return fc_to_gdf(fc)
        
    except Exception as e:
        logger.warning(f"Skipping point at index {row.Index} due to error: {str(e)}")
        return pd.DataFrame([])

def reproject(img): return img.reproject(crs="EPSG:4326", scale=10)


def get_italy_efm_rf():
    
    FAO = ee.FeatureCollection('FAO/GAUL_SIMPLIFIED_500m/2015/level0')
    country = FAO.filter(ee.Filter.eq("ADM0_NAME", 'Italy'))

    efm = (ee.ImageCollection('projects/mldp-partners/assets/preview/efm_v2_preview')
                .filterDate("2022-01-01", "2023-01-01")
                .filterBounds(country)
        )

    #TODO Train a new classifier: https://code.earthengine.google.com/ec9e4444f8846abe48dd56b408e3c20a
    efm_points = ee.FeatureCollection("projects/dhi-wetlands-403206/assets/dan_italy_train_points_efm_mrg_labels4rf")
    # efm_points = efm_points.filter(ee.Filter.lt('gww_label', 100))

    bandNames = efm.first().bandNames()
    # Trained with 70% of our data.
    efm_rf_dan_v2 = (ee.Classifier.smileRandomForest(numberOfTrees=150, minLeafPopulation=5)
                            # .setOutputMode('REGRESSION') # only for Regression
                            .train(
                                features=efm_points,
                                classProperty="labels4rf",
                                inputProperties=bandNames,
                            )
        )

    # TODO load pre-trained classifier: https://code.earthengine.google.com/77f25d62cf1313fb485d54b8e0f93e32
    efm_rf_puzhao = ee.Classifier.load('projects/dhi-wetlands-403206/assets/efm_rf_classifier_puzhao_points_used')
    efm_rf_dan = ee.Classifier.load('projects/dhi-wetlands-403206/assets/efm_rf_classifier_dan_points_used')
    # efm_rf_dan_v2 = ee.Classifier.load('projects/dhi-wetlands-403206/assets/efm_rf_classifier_dan_points_V2')

    efm_rf_pred_puzhao = efm.mosaic().classify(efm_rf_puzhao).rename('efm_rf')
    efm_rf_pred_dan = efm.mosaic().classify(efm_rf_dan).rename('efm_rf_dan')
    efm_rf_pred_dan_v2 = efm.mosaic().classify(efm_rf_dan_v2).rename('efm_rf_dan_v2')

    return efm_rf_pred_puzhao.addBands([efm_rf_pred_dan, efm_rf_pred_dan_v2])

#%%

""" python -m validation.step7_sample_validation_feature """
if __name__ == "__main__":
    
    import multiprocessing
    multiprocessing.freeze_support()

    import io
    from tqdm import tqdm
    from dask.distributed import Client, LocalCluster
    cluster = LocalCluster(n_workers=8, threads_per_worker=4, dashboard_address=':38787')
    client = Client(cluster)#timeout


    #%%

    country_name = 'italy'

    riparian_forest_italy = ee.Image("projects/global-wetland-watch/assets/RipCoast_mask_Europe_byte_COG").unmask(0).rename('riparian')

    # Water collection and built characteristics
    from download.ccdc import get_wetland_labels, get_fused_label
    wetland_label, intertidal_freq, low_tide_img, high_tide_img = get_wetland_labels(country=country_name)
    wetland_mask = wetland_label.gt(0).selfMask().rename('mask')

    fused_label = get_fused_label(country=country_name)

    corineLandCover = ee.Image('COPERNICUS/CORINE/V20/100m/2018').select('landcover').rename('corine')

    """ italy_ccdc_dl_v2 """
    ccdc_dl = (ee.ImageCollection("projects/dhi-wetlands-403206/assets/predictions")
                              .filter(ee.Filter.eq("feature", "ccdc"))
                              .filter(ee.Filter.eq("version", "v9"))
                              .map(reproject)
                              .sort("generated_time")
                )

    ccdc_dl = ccdc_dl.select(0).mosaic().rename("ccdc_dl")

    """ italy_efm_dl_v2 """
    efm_dl = (ee.ImageCollection("projects/dhi-wetlands-403206/assets/predictions")
                              .filter(ee.Filter.eq("feature", "efm"))
                              .filter(ee.Filter.eq("version", "v2"))
                              .map(reproject)
                              .sort("generated_time")
                )
    efm_dl = efm_dl.select(0).mosaic().rename("efm_dl")

    #TODO: add EFM-RF
    efm_rf = get_italy_efm_rf()

    from download.stat_rf import get_stat_rf, get_efm_rf
    stat_rf, stat_rf_smoothed = get_stat_rf()
    efm_rf, efm_rf_smoothed = get_efm_rf()

    stacked = ee.Image.cat([
                  corineLandCover,
                  riparian_forest_italy,
                  wetland_label.rename('gww_label'),
                  fused_label,
                  
                  ccdc_dl,
                  efm_dl,

                  efm_rf.rename('efm_rf'),
                  efm_rf_smoothed.rename('efm_rf_smoothed'),

                  stat_rf.rename('stat_rf'),
                  stat_rf_smoothed.rename('stat_rf_smoothed'),
            ])

    """ stratified points based on biome, wetland density, and wetland labels """
    filename = "italy_validation_points_filtered"
    pntfc = pd.read_csv(f"C:/DHI/gww-pytorch/validation/{filename}.csv")
    if 'index' not in pntfc.columns:
        pntfc = pntfc.reset_index()
    pntfc = pntfc.rename(columns={'index': 'idx'})

    # Extract longitude and latitude from shapely Point
    from shapely import wkt
    pntfc['geometry'] = pntfc['geometry'].apply(wkt.loads) # convert wkt into shapely polygon
    pntfc['longitude'] = pntfc['geometry'].apply(lambda point: point.x)
    pntfc['latitude'] = pntfc['geometry'].apply(lambda point: point.y)
    ddf = dd.from_pandas(pntfc, npartitions=10)

    # pntfc = pntfc[(pntfc.idx >=0) & (pntfc.idx < 100)] ##################### this is a subset 

    save_dir = Path(f"outputs/{filename}")
    save_dir.mkdir(exist_ok=True, parents=True)

    def sample_partition(partition, partition_info):
        partition_number = partition_info["number"]
        save_url = save_dir / f"training_points_partition_{partition_number}.csv"

        reinit_csv = True
        for row_idx, row in tqdm(enumerate(partition.itertuples())):
            df = sample_location(row)
            if df.shape[0] > 0:
                if reinit_csv:  
                    df.set_index('idx').to_csv(save_url)
                    reinit_csv = False
                else: 
                    df.set_index('idx').to_csv(save_url, mode='a', header=False, index=True)
            
    ddf.map_partitions(sample_partition, meta=(None, object)).compute()

    #%%

    """ merge all partitions into a single csv file """
    from pathlib import Path
    import dask.dataframe as dd
    import pandas as pd

    # filename = "fused_label_stratified_1k_per_cls_V1"
    # save_dir = Path("outputs_V1/dask_outputs") / filename
    # save_dir.mkdir(exist_ok=True, parents=True)

    ddf = dd.read_csv(save_dir / f"training_points_partition_*.csv", 
                      on_bad_lines='skip', 
                      assume_missing=True) 
    
    df = ddf.compute()
    df.set_index('idx').to_csv(f"{filename}_20250930.csv")

    # Clean up
    client.close()
    cluster.close()




        







