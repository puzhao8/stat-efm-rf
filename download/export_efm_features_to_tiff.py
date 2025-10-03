import ee
import logging
import multiprocessing
import requests
import shutil
from retry import retry
from pathlib import Path

import rasterio
import time

logging.getLogger('rasterio').setLevel(logging.ERROR)
logging.getLogger('googleapiclient.http').setLevel(logging.ERROR)

from download.ccdc_V0 import stack_features

"""
This tool demonstrates extracting data from Earth Engine using parallel
request and getThumbURL.
"""

ee.Initialize(opt_url='https://earthengine-highvolume.googleapis.com')


cell_size = 5
SCALE = 10
PATCHSIZE = 128


FEATURES = [f"A{str(i).zfill(2)}" for i in range(0, 64)]

# TOPO = ['twi', 'elevation', 'gww_hand_1000'] # 'gww_hand_100', 'gww_hand_1000', 'gww_hand_100K'
LABELS = ['fused_label']
FEATURES = FEATURES + LABELS



def create_mean_std_images(mean_std_dict):
    """
    Convert MEAN_STD_DICT into ee.Image objects for mean and std.

    Args:
        mean_std_dict (dict): Dictionary with 'mean' and 'std' for each band.

    Returns:
        (ee.Image, ee.Image): Tuple of mean Image and std Image.
    """
    band_names = list(mean_std_dict.keys())
    mean_values = [mean_std_dict[band]['mean'] for band in band_names]
    std_values = [mean_std_dict[band]['std'] for band in band_names]

    # Create ee.Image for mean and std
    mean_image = ee.Image.constant(mean_values).rename(band_names)
    std_image = ee.Image.constant(std_values).rename(band_names)

    return mean_image, std_image

# # Create mean and std ee.Image
# mean_image, std_image = create_mean_std_images(mean_std_dict)

# # Normalize the image
# normalized_image = image.subtract(mean_image).divide(std_image)

@retry(tries=10, delay=1, backoff=2)
def getResult(index, row):
    """Handle the HTTP requests to download an image."""
    idx = row[0]
    point = row[1]
    try:
        # properties = point["properties"]
        
        # Generate the desired image from the given point.
        # point = ee.Geometry.Point(point['geometry']['coordinates'])

        point = ee.Geometry.Point([point.lon, point.lat])
        region = point.buffer(SCALE * PATCHSIZE // 2).bounds()

        # ccdc
        # image = (stack_features(check_date="2022-07-01", version='v1')
        #             .select(FEATURES)
        #     )
        
        
        # labels
        world_cover = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map') # Define the world cover dataset path
        uni_labels = [11,   13,   14,   21,   22,   31,   32,   33,  121,  122,  124,
                131,  212,  231,  411,  421,  422,  511, 1311, 2313, 3112, 3311,
                4114, 4115, 5123, 5124, 5130, 5132]
        
        wetland_label = ee.ImageCollection("projects/global-wetland-watch/assets/labels/Africa/Algeria").mosaic() # .map(function(img){return img.reproject({crs: "EPSG:4326", scale: 10})})
        wetland_label = wetland_label.remap(uni_labels, uni_labels, 0).rename('wetland_label')
        fused_label = world_cover.where(wetland_label.gt(0), wetland_label).rename('fused_label')
        
        # EFM features
        image = (ee.ImageCollection('projects/mldp-partners/assets/preview/efm_v2_preview')
                    .filterDate("2022-01-01", "2023-01-01")
                    .filterBounds(region)
                    .mosaic()
                    .addBands(fused_label)
                ).select(FEATURES)
                

        # GEO_TIFF
        url = image.float().getDownloadURL({
            'region': region,
            'dimensions': f'{PATCHSIZE}x{PATCHSIZE}',
            # 'crs': properties["epsg"],
            'crs': 'EPSG:4326',
            'format': 'GEO_TIFF'
        })

        # Handle downloading the actual pixels.
        r = requests.get(url, stream=True)
        if r.status_code != 200:
            r.raise_for_status()

        # tile_name = point.Index
        # filename = save_dir / f"{tile_name}.tif"

        filename = save_dir / f'tile_{str(idx).zfill(6)}.tif'
        
        with open(filename, 'wb') as out_file:
            shutil.copyfileobj(r.raw, out_file)

        print(f"{idx} done!")
        
        # Reopen the saved GeoTIFF and add band names
        with rasterio.open(filename, "r+") as dst:
            for i in range(1, dst.count + 1):  # Loop through each band
                if i <= len(FEATURES):  # Ensure the band name exists
                    dst.set_band_description(i, FEATURES[i - 1])

    except Exception as e:
        print(e)
        raise


if __name__ == '__main__':

    logging.basicConfig()

    import os
    import pandas as pd

    n_cpus = os.cpu_count()
    print(f"n_cpus: {n_cpus}")
    
    if True:

        # # Colombia
        # country_name = 'Colombia'
        # df_train = pd.read_csv("sampled_points/Colombia_grid_20km_samples_per_class_5K_train_points.csv")
        # df_test = pd.read_csv("sampled_points/Colombia_grid_20km_samples_per_class_5K_test_points.csv")

        # Algeria
        country_name = 'Algeria'
        df_train = pd.read_csv("data/algeria_sampled_points/Algeria_1K_per_cls_train_points.csv")
        df_test = pd.read_csv("data/algeria_sampled_points/Algeria_1K_per_cls_test_points.csv")


        df_dict = {
            'train': df_train,
            'test': df_test
        }
        
        for phase in ['test', 'train']:

            save_dir = Path("inputs") / "efm_features" / f"{country_name}_tiles_{phase}"
            save_dir.mkdir(exist_ok=True, parents=True)

            time_start = time.time()

            pool = multiprocessing.Pool(n_cpus)
            pool.starmap(getResult, enumerate(df_dict[phase].iterrows()))
            pool.close()

            time_end = time.time()
            print(f"Time used (min): {(time_end - time_start) / 60}")
