import ee
import logging
import multiprocessing
import requests
import shutil
from retry import retry
from pathlib import Path

import rasterio
import time

import os
import argparse
import pandas as pd

logging.getLogger('rasterio').setLevel(logging.ERROR)
logging.getLogger('googleapiclient.http').setLevel(logging.ERROR)

# from download.ccdc import stack_features

# ls -1 /home/p/u/puzhao/gww_datastore/inputs/italy/stat_tiles_256_test | wc -l
# du -sh /home/p/u/puzhao/gww_datastore/inputs/colombia # show size of folder

"""
This tool demonstrates extracting data from Earth Engine using parallel
request and getThumbURL.
"""


from download.feature_bank import get_fused_label, get_features


@retry(tries=10, delay=1, backoff=2)
def getResult(index, row):
    """Handle the HTTP requests to download an image."""
    idx = row[0]
    point = row[1]
    
    filename = save_dir / f'tile_{str(idx).zfill(6)}.tif'
    if not filename.exists():
        # print(filename)
        try:
            # properties = point["properties"]
            
            # Generate the desired image from the given point.
            # point = ee.Geometry.Point(point['geometry']['coordinates'])

            point = ee.Geometry.Point([point.lon, point.lat])
            region = point.buffer(SCALE * PATCHSIZE // 2).bounds()

            image, bandList = get_features(
                                    country_name=country_name, 
                                    feature_name=feature_name, 
                                    aoi=region, 
                                    label_band=label_band
                                )


            # GEO_TIFF
            url = image.getDownloadURL({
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
            
            with open(filename, 'wb') as out_file:
                shutil.copyfileobj(r.raw, out_file)

            print(f"{idx} done!")
            
            # Reopen the saved GeoTIFF and add band names
            with rasterio.open(filename, "r+") as dst:
                for i in range(1, dst.count + 1):  # Loop through each band
                    if i <= len(bandList):  # Ensure the band name exists
                        dst.set_band_description(i, bandList[i - 1])
                        
        # except AttributeError as e:
        #     print(e)

        except Exception as e:
            print(e)



"""
python -m download.export_train_patches_to_tiff -country_name=Colombia -feature_name=ccdc -label_band=fused_label -scale=10 -patch_size=256 -project=global-wetland-watch -v
"""
if __name__ == '__main__':

    logging.basicConfig()
    
    # Create the parser
    parser = argparse.ArgumentParser(description='export training patches according to train/test points')
    
    root_dir = Path("C:/gww_datastore/inputs")

    # Add arguments
    parser.add_argument('-country_name', '--country_name', type=str, help='country name', default="Italy", required=False)
    parser.add_argument('-feature_name', '--feature_name', type=str, help='Feature Name: [ccdc/efm/stat]', default='ccdc', required=False)
    parser.add_argument('-label_band', '--label_band', type=str, help='label band', default=None, required=False)
    parser.add_argument('-scale', '--scale', type=int, help='scale in meters', default=10, required=False)
    parser.add_argument('-patch_size', '--patch_size', type=int, help='patch size', default=256, required=False)
    parser.add_argument('-max_cpus', '--max_cpus', type=int, help='max cpus', default=32, required=False)
    parser.add_argument('-project', '--project', type=str, help='project', default='dhi-wetlands-403206', required=False)
    parser.add_argument('-v', '--verbose', action='store_true', help='Increase output verbosity')

    # Parse the arguments
    args = parser.parse_args()
        
    
    # # CONFIG
    # country_name = "Italy" # "Algeria" # Italy, Colombia, East Afria
    # feature_name = "efm" # ccdc, efm, stat (400: User memory limit exceeded.)
    # label_band = 'fused_label' # 'fused_label'
    
    country_name = args.country_name
    feature_name = args.feature_name
    label_band = args.label_band
    max_cpus = args.max_cpus
    
    SCALE = args.scale
    PATCHSIZE = args.patch_size

    print("---------- Train Patches Downloading ... -----------")
    print(f"{country_name}-{feature_name}-{label_band}: {PATCHSIZE}x{PATCHSIZE} at {SCALE}m")


    
    if True:

        if "colombia" == country_name.lower():
            # Colombia
            df_train = pd.read_csv("data/colombia_v1/Colombia_grid_20km_train_points_minDist_1280.csv")
            df_test = pd.read_csv("data/colombia_v1/Colombia_grid_20km_test_points_minDist_1280.csv")

        elif "algeria" == country_name.lower():
            # Algeria
            df_train = pd.read_csv("data/algeria/Algeria_1K_per_cls_train_points.csv")
            df_test = pd.read_csv("data/algeria/Algeria_1K_per_cls_test_points.csv")

        elif 'italy' == country_name.lower():
            df_train = pd.read_csv("data/italy/Italy_grid_20km_samples_per_class_2K_train_points.csv")
            df_test = pd.read_csv("data/italy/Italy_grid_20km_samples_per_class_2K_test_points.csv")

        else:
            pass


        df_dict = {
            'train': df_train,
            'test': df_test
        }
        
        
        n_cpus = min(os.cpu_count(), max_cpus)
        print(f"n_cpus: {n_cpus}")
    
        for phase in ['test', 'train']:
        # for phase in ['train']:

            save_dir =  root_dir / country_name.lower() / f"{feature_name}_tiles_{PATCHSIZE}_{phase}_v0"
            save_dir.mkdir(exist_ok=True, parents=True)

            time_start = time.time()

            pool = multiprocessing.Pool(n_cpus)
            pool.starmap(getResult, enumerate(df_dict[phase].iterrows()))
            pool.close()

            time_end = time.time()
            print(f"Time used (min): {(time_end - time_start) / 60}")
