
# GEE Stratification Grid: https://code.earthengine.google.com/c851d747db39f256640277ee2d073ed5?noload=1
# GEE Stratification Grid 10km https://code.earthengine.google.com/6b34b8b09340e27436a3b1a54b6fb7f3

#%%
import ee
import re
import geemap
import dask
import dask.dataframe as dd
import random
import pandas as pd
from pathlib import Path
from retry import retry
from requests.exceptions import HTTPError 

ee.Initialize()


""" Sample time series over a given point """
# point = ee.Geometry.Point([-72.19594365263514, 4.556298580150745])

def fc_to_gdf(fc):
    try:
        df = geemap.ee_to_gdf(fc)
        return df
    
    except Exception as e:
        print("----> ", e)
        # if str(e) == "User memory limit exceeded.": return 
        # else: return geemap.ee_to_gdf(fc)
        return pd.DataFrame()



# @retry(HTTPError, tries=10, delay=2, max_delay=60)
# def sample_location(row):
#     # print(row['system:index'], row.longitude, row.latitude)
#     print(row.Index, row.longitude, row.latitude)
#     point = ee.Geometry.Point([row.longitude, row.latitude])

#     fc = stack.reduceRegions(
#                     collection=ee.FeatureCollection([point]), 
#                     reducer=ee.Reducer.mean(), 
#                     scale=10,
#                     crs='EPSG:4326', # TODO: use global or local projection ?
#                     tileScale=4
#                 ).map(lambda x: x.set({
#                                 'idx': row.Index,
#                                 'lon': row.longitude,
#                                 'lat': row.latitude,
#                             }))
    
#     return fc_to_gdf(fc)


def delete_directory_contents(dir_path):
    for item in dir_path.iterdir():
        if item.is_dir():
            delete_directory_contents(item)
            item.rmdir()
        else:
            item.unlink()


def ee_poly(wkt_polygon):
    # wkt_polygon = 'POLYGON ((-70.30215413519376 2.829693144976493, -70.29317098235256 2.829693144976493, -70.29317098235256 2.8386762978176883, -70.30215413519376 2.8386762978176883, -70.30215413519376 2.829693144976493))'
    coords_text = re.findall(r"[\d\.-]+ [\d\.-]+", wkt_polygon)
    coords = [tuple(map(float, coord.split())) for coord in coords_text]
    return ee.Geometry.Polygon([coords])

def handle_exception(result):
    return ee.Algorithms.If(
      ee.Algorithms.IsEqual(result, None),
      ee.Number(-1), # Default or error code if 'wetland_label' does not cover 'g'
      ee.Number(result).toInt16(),
    )


def tide_composites(collection, filter_):
    cs7 = ee.Filter.eq('cs', 0.7)
    cs55 = ee.Filter.eq('cs', 0.55)
    cs35 = ee.Filter.eq('cs', 0.35)
    
    c_7 = collection.filter(filter_).filter(cs7).mean()
    c_55 = collection.filter(filter_).filter(cs55).mean()
    c_35 = collection.filter(filter_).filter(cs35).mean()
    c = c_7.updateMask(c_7.select('count').gte(3)).unmask(
        c_55.updateMask(c_55.select('count').gte(3))).unmask(c_35)
    
    return c

# def get_wetland_labels():
#     # Coastal data
#     lowtide = ee.ImageCollection('projects/global-wetland-watch/assets/coastal/low-tide')
#     hightide = ee.ImageCollection('projects/global-wetland-watch/assets/coastal/high-tide')
#     intertidal = ee.ImageCollection('projects/global-wetland-watch/assets/coastal/intertidal').select(['intertidal', 'imageCount'])
    
#     long_ts = ee.Filter.And(ee.Filter.eq('start', 2017), ee.Filter.eq('end', 2022))
#     p1 = ee.Filter.And(ee.Filter.eq('start', 2017), ee.Filter.eq('end', 2019))
#     p2 = ee.Filter.And(ee.Filter.eq('start', 2020), ee.Filter.eq('end', 2022))
    
#     ht2 = tide_composites(hightide, p2)
#     lt2 = tide_composites(lowtide, p2)
#     dif2 = ht2.subtract(lt2)
#     int_lt2 = intertidal.filter(p2).filter(ee.Filter.eq('tide_filter', 'true')).mean().selfMask()
#     int_at2 = intertidal.filter(p2).filter(ee.Filter.eq('tide_filter', 'false')).mean().selfMask()
    
#     # Water data
#     water_col = ee.ImageCollection('projects/global-wetland-watch/assets/features/water') \
#         .merge(ee.ImageCollection('projects/global-wetland-watch/assets/preview/water'))
    
#     builtChar = ee.Image("JRC/GHSL/P2023A/GHS_BUILT_C/2018").select('built_characteristics')
#     urbanMask = ee.Image("JRC/GHSL/P2023A/GHS_BUILT_S_10m/2018").gt(0).reduce(ee.Reducer.anyNonZero()).Or(builtChar.gte(5)).Not()
    
#     all_water = water_col.map(lambda i: i.select("water.*").gt(70).reduce(ee.Reducer.sum()).rename('sum') \
#                               .addBands(i.select("water.*").gt(70).reduce(ee.Reducer.count()).rename('count')))
    
#     all_water_sum = all_water.select('sum').sum()
#     all_water_count = all_water.select('count').sum()
#     all_water_swf = all_water_sum.divide(all_water_count).multiply(100).byte()
    
#     # Coastal predictions
#     preds = ee.ImageCollection('users/geo4gras/colombia-coastpred2').mosaic()
#     argmax = preds.arrayArgmax().arrayGet(0).rename('classification')
#     pred_mask = argmax.lte(5)
#     wetlandprob = preds.arraySlice(0, 0, 6).arrayReduce(ee.Reducer.sum(), [0]).arrayGet(0).rename('wetland_probability')
#     wetlandprob_mask = wetlandprob.gte(60).And(pred_mask)
#     maxprob = preds.arrayReduce(ee.Reducer.max(), [0]).arrayGet(0).rename('class_probability')
#     coastal = argmax.remap([0, 1, 3, 4], [0, 1, 3, 4]).addBands([wetlandprob, maxprob]).updateMask(wetlandprob_mask)
    
#     # Inland predictions
#     preds = ee.ImageCollection('users/geo4gras/colombia-pred3').mosaic()
#     argmax = preds.arrayArgmax().arrayGet(0).rename('classification')
#     pred_mask = argmax.lte(5)
#     wetlandprob = preds.arraySlice(0, 0, 6).arrayReduce(ee.Reducer.sum(), [0]).arrayGet(0).rename('wetland_probability')
#     wetlandprob_mask = wetlandprob.gte(60).And(pred_mask)
#     maxprob = preds.arrayReduce(ee.Reducer.max(), [0]).arrayGet(0).rename('class_probability')
#     inland = argmax.add(10).remap([10, 11, 12, 13, 14], [10, 11, 12, 13, 14]).addBands([wetlandprob, maxprob]).updateMask(wetlandprob_mask)
    
#     # Riverine/Lacustrine predictions
#     water_mask = coastal.select('wetland_probability').unmask(inland.select('wetland_probability'))
#     riverine = ee.ImageCollection('projects/unep-sdg661/GWW/riverine').filter(ee.Filter.stringContains('system:index', 'clf10')).mosaic().add(20).rename('classification')
#     riverine = riverine.addBands([water_mask, ee.Image().rename('class_probability')]).updateMask(all_water_swf.gt(0))
    
#     # Merged result
#     final = coastal.updateMask(coastal.select(0).mask().And(inland.select(0).neq(13))) \
#         .unmask(inland.updateMask(inland.select(0).mask())) \
#         .unmask(riverine) \
#         .updateMask(urbanMask)
    
#     wetland_label = final.select('remapped').where(final.select('remapped').eq(26), 25).int().rename('wetland_label')
    
#     return wetland_label


def calculate_wetland_stats(grid_feature):
    # Get the geometry of each grid cell
    aoi = grid_feature.geometry()
    
    # Calculate frequency histogram for each wetland type within the grid cell
    stats = fused_label.reduceRegion(
        reducer=ee.Reducer.frequencyHistogram(),
        geometry=aoi,
        scale=10,  # Scale of the wetland dataset (adjust if necessary)
        maxPixels=10e20
    )
    
    # Extract and process the histogram
    stats_dict = ee.Dictionary(stats.get('fused_label'))  # Assuming the band name is 'label'
    def set_properties(key, feature):
        value = ee.Number(stats_dict.get(key, 0))  # Get the area value for each wetland type
        return ee.Feature(feature).set(ee.String('type_').cat(ee.Number.parse(key).int().format()), value.round().int())
    
    def set_properties_from_num(key, feature):
        key_str = ee.Number(key).int().format()
        value = ee.Number(stats_dict.get(key_str, 0))  # Get the area value for each wetland type
        return ee.Feature(feature).set(ee.String('type_').cat(key_str), value.round().int())
    
    cell_with_properties = all_class_values.iterate(set_properties_from_num, grid_feature) # wetland classes

    # print(stats_dict.keys().getInfo(), 'keys')
    # cell_with_properties = stats_dict.keys().iterate(set_properties, cell_with_properties)
    return ee.Feature(cell_with_properties)

def reproject(img): return img.reproject(crs="EPSG:4326", scale=10)

def add_homogeneity(pt):
    # Create a 100m buffer around the point and get its bounds
    buffer = pt.buffer(100).bounds()
    
    # Get the class ID from the point properties
    class_id = ee.Number(pt.get('italy_ccdc_dl_v2'))
    
    # Create a mask for pixels matching the class ID
    class_masked = stacked.select('italy_ccdc_dl_v2').eq(class_id)
    
    # Calculate statistics within the buffer
    stats = class_masked.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=buffer.geometry(),
        scale=10,
        maxPixels=1e9,  # Increased maxPixels
        bestEffort=True,
        tileScale=8
    )
    
    # Return a feature with the homogeneity score and class ID
    return ee.Feature(pt).set({
        'class_id': class_id,
        'homogeneity': ee.Number(stats.get('italy_ccdc_dl_v2')),
    })


@retry(HTTPError, tries=10, delay=2, max_delay=60)
def stratified_sampling_by_cell(cell):
    # print(cell)

    seed = random.randint(max(0, cell.Index-10), cell.Index+10)
    cell_n_per_cls = list(cell[-length:])
    assert len(cell_n_per_cls) == len(classValues), "cell_n_per_cls and classValues must be the same length"

    points = stacked.stratifiedSample(
                        numPoints=1,
                        classBand='italy_ccdc_dl_v2',
                        region=ee_poly(cell.geometry),
                        scale=10,
                        projection='EPSG:4326',
                        seed=seed,
                        classValues=classValues,
                        classPoints=cell_n_per_cls,
                        dropNulls=True,
                        tileScale=4,
                        geometries=True
                    ).map(lambda p: p.set({
                            'idx': seed,
                            'cell_name': cell.cell_name,
                            'BIOME_NUM': cell.BIOME_NUM,
                            'density_class': cell.density_class,
                        }))
    
    points = points.filter(ee.Filter.notNull(['system:index']))
    points = points.map(add_homogeneity)
    return fc_to_gdf(points)

#%%

""" python -m stratification.step5_stratified_sampling_validation_points """
if __name__ == "__main__":
    
    #%%
    import multiprocessing
    multiprocessing.freeze_support()

    import io
    from dask.distributed import Client, LocalCluster
    cluster = LocalCluster(n_workers=8, threads_per_worker=4, dashboard_address=':38787')
    client = Client(cluster) # timeout

    #%%

    """ Configuration """
    country_name = "Italy" # "East_Africa" # 

    wetland_class_values = [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 34, 35]
    world_cover_values = [110, 120, 130, 140, 150, 160, 170, 180, 190, 195, 200] # non-wetland classes: 110, 120, 130, 140, 150, 160, 170,
    
    all_class_values = wetland_class_values + world_cover_values
    all_class_strings = [str(cls) for cls in all_class_values]

    # Defining the variables as in the JavaScript example
    ecoRegions = ee.FeatureCollection("RESOLVE/ECOREGIONS/2017")
    BIOME = ecoRegions.reduceToImage(['BIOME_NUM'], ee.Reducer.first()).rename('BIOME_NUM')
    ECO_ID = ecoRegions.reduceToImage(['ECO_ID'], ee.Reducer.first()).rename('ECO_ID')

    # Print the images (indirectly since direct print is not possible as in JS, we use getInfo() or add to a map)
    # print(BIOME.getInfo(), ECO_ID.getInfo())

    # Water collection and built characteristics
    from download.ccdc import get_wetland_labels, get_fused_label
    wetland_label, intertidal_freq, low_tide_img, high_tide_img = get_wetland_labels(country=country_name)
    wetland_mask = wetland_label.gt(0).selfMask().rename('mask')

    fused_label = get_fused_label(country=country_name)

    corineLandCover = ee.Image('COPERNICUS/CORINE/V20/100m/2018').select('landcover').rename('corine')

    """ italy_ccdc_dl_v2 """
    italy_ccdc_dl_v2 = (ee.ImageCollection("projects/dhi-wetlands-403206/assets/predictions")
                              .filter(ee.Filter.eq("feature", "ccdc"))
                              .filter(ee.Filter.eq("version", "v9"))
                              .map(reproject)
                              .sort("generated_time")
                )

    italy_ccdc_dl_v2 = italy_ccdc_dl_v2.select(0).mosaic().rename("italy_ccdc_dl_v2")

    """ italy_efm_dl_v2 """
    italy_efm_dl_v2 = (ee.ImageCollection("projects/dhi-wetlands-403206/assets/predictions")
                              .filter(ee.Filter.eq("feature", "efm"))
                              .filter(ee.Filter.eq("version", "v2"))
                              .map(reproject)
                              .sort("generated_time")
                )
    italy_efm_dl_v2 = italy_efm_dl_v2.select(0).mosaic().rename("italy_efm_dl_v2")

    stacked = ee.Image.cat([
                  corineLandCover,
                  fused_label,
                  italy_ccdc_dl_v2,
                  italy_efm_dl_v2
                ]) 




    #%%
    import os
    import time
    time_start = time.time()

    save_dir = Path("outputs/outputs_grids")
    filename = f"{country_name}_grid_20km_validation_debug_v2"

    dfN = dd.read_csv(save_dir / f"{country_name}_grid_20km_points_allocated_per_class.csv")
    classValues = [int(cls) for cls in dfN.columns if cls in all_class_strings]
    length = len(classValues)

    # classValues = [int(cls) for cls in list(dfN.columns[-37:])]
    print(f"classValues: {classValues}")
    print(dfN)

    save_dir_partition = save_dir / filename
    save_dir_partition.mkdir(exist_ok=True, parents=True)

    n_cpus = os.cpu_count()
    print(f"num_of_cpu_cores: {n_cpus}")

    ddf = dfN.repartition(npartitions=4*n_cpus)

    def sample_partition(partition, partition_info):
        partition_number = partition_info["number"]
        save_url = save_dir_partition / f"grid_partition_{partition_number}.csv"

        reinit_csv = True
        for row_idx, row in enumerate(partition.itertuples()):
            print(row.cell_name, row.Index)
            print()
            # print(row)

            df = stratified_sampling_by_cell(row)
            if df.shape[0] >  0:
                if reinit_csv:  
                    df.set_index('idx').to_csv(save_url)
                    reinit_csv = False
                else: 
                    df.set_index('idx').to_csv(save_url, mode='a', header=False, index=True)
            
    ddf.map_partitions(sample_partition, meta=(None, object)).compute()

    time_end = time.time()
    print(f"time used: {(time_end - time_start) / 60} min!")

    #%%

    """ merge all partitions into a single csv file """
    from pathlib import Path
    import dask.dataframe as dd
    import pandas as pd

    # filename = f"{country_name}_grid_20km_strata"
    # save_dir = Path("outputs/outputs_grids/colombia_grid_20km")
    # save_dir.mkdir(exist_ok=True, parents=True)

    ddf = dd.read_csv(save_dir_partition / f"grid_partition_*.csv", 
                      on_bad_lines='skip', 
                      assume_missing=True) 
    
    df = ddf.compute()
    df = df.drop(columns='idx')
    df.reset_index().to_csv(save_dir / f"{filename}_validation_points.csv", index=False)
    
