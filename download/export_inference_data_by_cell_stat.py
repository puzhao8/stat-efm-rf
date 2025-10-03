import os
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

import argparse

# ls -1 /home/p/u/puzhao/gww_datastore/inputs/italy/infer_tiles_stat | wc -l
# du -sh /home/p/u/puzhao/gww_datastore/outputs/italy/predictions_efm # show size of folder

"""
This tool demonstrates extracting data from Earth Engine using parallel
request and getThumbURL.
"""

ee.Initialize(opt_url='https://earthengine-highvolume.googleapis.com')


from download.feature_bank import get_features



@retry(tries=10, delay=1, backoff=2)
def getResult(index, feature):
    """Handle the HTTP requests to download an image."""
    
    properties = feature["properties"]
    region = feature["geometry"]
    tile_name = properties["name"]
    filename = save_dir / f"{tile_name}.tif"
    
    try:
        
        # if tile_name in missing_cells:
        if not filename.exists():
            
            # image, bandList = get_features(
            #                     country_name=country_name, 
            #                     feature_name=feature_name, 
            #                     aoi=region, 
            #                     label_band=label_band
            #                 )
            

            # GEO_TIFF
            url = image.getDownloadURL({
                'region': region,
                # 'dimensions': f'{PATCHSIZE}x{PATCHSIZE}',
                'scale': 10,
                'crs': "EPSG:4326",
                # 'crs': properties["epsg"],
                'format': 'GEO_TIFF'
            })

            # Handle downloading the actual pixels.
            r = requests.get(url, stream=True)
            if r.status_code != 200:
                r.raise_for_status()

            # filename = save_dir / f"{tile_name}.tif"
            # filename = save_dir / f'tile_{str(index).zfill(5)}.tif'

            with open(filename, 'wb') as out_file:
                shutil.copyfileobj(r.raw, out_file)

            print(f"{index}: {tile_name} done!")

            # Reopen the saved GeoTIFF and add band names
            with rasterio.open(filename, "r+") as dst:
                for i in range(1, dst.count + 1):  # Loop through each band
                    if i <= len(bandList):  # Ensure the band name exists
                        dst.set_band_description(i, bandList[i - 1])

    except Exception as e:
        print(e)
        raise


"""
python -m download.export_inference_data_by_cell -country_name=Italy -feature_name=stat  -max_cpus=32 -v
"""

if __name__ == '__main__':

    logging.basicConfig()
    
    # Create the parser
    parser = argparse.ArgumentParser(description='export inference data by cell')

    # Add arguments
    parser.add_argument('-country_name', '--country_name', type=str, help='country name', default="Italy", required=False)
    parser.add_argument('-feature_name', '--feature_name', type=str, help='Feature Name: [ccdc/efm/stat]', default='ccdc', required=False)
    parser.add_argument('-label_band', '--label_band', type=str, help='label band', default=None, required=False)
    parser.add_argument('-max_cpus', '--max_cpus', type=int, help='max cpus', default=32, required=False)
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

    print()
    print("---------- Inference Data Downloading ... -----------")
    print(f"{country_name}-{feature_name}-{label_band}")

    SCALE = 10
    PATCHSIZE = 512

    root_dir = Path("/home/p/u/puzhao/gww_datastore/inputs")
    save_dir = root_dir / country_name.lower() / f"infer_tiles_{feature_name}_rescaled_v1"
    save_dir.mkdir(exist_ok=True, parents=True)

    FAO = ee.FeatureCollection("FAO/GAUL_SIMPLIFIED_500m/2015/level0")
    cell_5km = ee.FeatureCollection("projects/global-wetland-watch/assets/grids/MajorTOM_cell_5km")

    if "colombia" == country_name.lower():
        # # Colombia EO4WI 
        # aoi = ee.Geometry.Polygon(  [[[-75.3792893914958, 9.457278859547024],  [-75.3792893914958, 7.746462455584046],  [-73.60774398133955, 7.746462455584046],  [-73.60774398133955, 9.457278859547024]]], None, False); # eo4wi
        
        # Colombia West Coastal
        aoi = ee.Geometry.Polygon(
            [[[-79.1827513482511, 9.295901996761545],
              [-79.1827513482511, 0.07548071746275448],
              [-76.1615111138761, 0.07548071746275448],
              [-76.1615111138761, 9.295901996761545]]])   
        
        # # Colombia Bottom-right
        # aoi = ee.Geometry.Polygon(  [[[-76.0955931451261, 7.46999943469164],  [-76.0955931451261, -4.501180911927974],  [-66.7572142388761, -4.501180911927974],  [-66.7572142388761, 7.46999943469164]]])
    
    elif "algeria" == country_name.lower():
        # # Algeria North
        # aoi = ee.Geometry.Polygon(  [[[-2.388324823539243, 37.651931584007954],  [-2.388324823539243, 31.75930801875448],  [9.202251348335757, 31.75930801875448],  [9.202251348335757, 37.651931584007954]]])
        
        # Algeria North Coast
        aoi = ee.Geometry.Polygon( [[[7.1175430577443155, 37.113585744702206],
            [7.1175430577443155, 36.325431961404156],
            [8.757252530400566, 36.325431961404156],
            [8.757252530400566, 37.113585744702206]]])
        
    elif "italy" == country_name.lower():
        aoi = ee.Geometry.Polygon( 
            [[[8.46279226521799, 46.19223118186648],
            [8.46279226521799, 45.95214561348559],
            [8.83632742146799, 45.95214561348559],
            [8.83632742146799, 46.19223118186648]]], None, False)
            
    else:
        pass
        
    # country = FAO.filter(ee.Filter.inList("ADM0_NAME", [country_name]))
    country = FAO.filter(ee.Filter.eq("ADM0_NAME", country_name.capitalize())).union(ee.ErrorMargin(100)).geometry().buffer(2000)
    cells = cell_5km.filterBounds(country)#.filterBounds(aoi) # 
    # print(cells.aggregate_array("name").getInfo()) 

    cell_list = cells.toList(cells.size()).getInfo()
    print(f"total number of locations: {len(cell_list)}")
    
    # ready_cells = os.listdir("/home/p/u/puzhao/gww_datastore/inputs/italy/infer_tiles_ccdc")
    # ready_cells = [cell[:-4] for cell in ready_cells]
    
    # missing_cells = list(set(cells.aggregate_array("name").getInfo()) - set(ready_cells))
    # missing_cells = ["226U_76R"]
    
    # print(f"number of ready 5km tiles: {len(ready_cells)}")
    # print(f"number of missing 5km tiles: {len(missing_cells)}")
    
    aoi = ee.Geometry.Polygon([[[8.141233546947797, 45.872380390828866],
          [8.141233546947797, 44.619370226061434],
          [9.723264796947797, 44.619370226061434],
          [9.723264796947797, 45.872380390828866]]])
    
    image, bandList = get_features(
                    country_name=country_name, 
                    feature_name=feature_name, 
                    aoi=aoi, 
                    label_band=label_band
                )

    if True:
        time_start = time.time()

        n_cpus = min(os.cpu_count(), max_cpus)
        print(f"n_cpus: {n_cpus}")
    
        pool = multiprocessing.Pool(n_cpus)
        pool.starmap(getResult, enumerate(cell_list))
        pool.close()

        time_end = time.time()
        print(f"Time used (min): {(time_end - time_start) / 60}")