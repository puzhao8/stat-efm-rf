""" python -m download.export_stat_feature_to_asset """
# GEE export tiles: https://code.earthengine.google.com/6972bc6603b3415a03ed750403b98391

import ee

# Authenticate and initialize
# ee.Authenticate()
ee.Initialize(opt_url='https://earthengine-highvolume.googleapis.com', project="dhi-wetlands-403206")


country_name = 'italy'
feature_name = 'stat'

from download.feature_bank import get_features
    
# cell_100km = ee.FeatureCollection("projects/global-wetland-watch/assets/grids/MajorTOM_cell_100km")
# cell_20km = ee.FeatureCollection("projects/global-wetland-watch/assets/grids/MajorTOM_cell_20km")

# # cell_name = '10U_83L'
# # cell = cell_20km.filter(ee.Filter.eq("name", cell_name)).first()

    
""" tile-wise exports """
def do_buffer(f): return f.buffer(-2000)

FAO = ee.FeatureCollection("FAO/GAUL_SIMPLIFIED_500m/2015/level0")
country_boundary = FAO.filter(ee.Filter.eq("ADM0_NAME", "Italy"))
grid_100km = ee.FeatureCollection("projects/global-wetland-watch/assets/grids/MajorTOM_cell_100km")

cells = grid_100km.filterBounds(country_boundary.map(do_buffer))
cell_names = cells.aggregate_array("name").distinct().getInfo()

print(f"number of cells: {len(cell_names)}")

# for cell_name in cell_names:
for cell_name in cell_names:
    print(cell_name)
    
    cell = grid_100km.filter(ee.Filter.eq("name", cell_name)).first()
    aoi = cell.geometry()#.buffer(640).bounds()
    
    # image = get_feature(aoi, feature_name=feature_name)
    image, bandList = get_features(country_name=country_name, feature_name=feature_name, aoi=aoi, label_band=True)
    

    if True:
        # Export the image to Google Cloud Storage
        task = ee.batch.Export.image.toAsset(
            image=image.int16(),
            description=f"stat_{cell_name}",
            assetId=f"projects/global-wetland-watch/assets/features/stat/stat_100km_{cell_name}",
            region=aoi,
            scale=10,
            crs=cell.get("epsg").getInfo(),
            maxPixels=1e13,
        )

        # Start the task
        task.start()