""" python -m download.export_inference_data_to_gcs """
# GEE export tiles: https://code.earthengine.google.com/6972bc6603b3415a03ed750403b98391

import ee

# Authenticate and initialize
# ee.Authenticate()
ee.Initialize(opt_url='https://earthengine-highvolume.googleapis.com', project="dhi-wetlands-403206")


country_name = 'italy'
feature_name = 'stat'

from download.feature_bank import get_features
    
cell_100km = ee.FeatureCollection("projects/global-wetland-watch/assets/grids/MajorTOM_cell_100km")
cell_20km = ee.FeatureCollection("projects/global-wetland-watch/assets/grids/MajorTOM_cell_20km")

# cell_name = '10U_83L'
# cell = cell_20km.filter(ee.Filter.eq("name", cell_name)).first()



    
""" tile-wise exports """

aoi_inland = ee.Geometry.Polygon(
        [[[8.655168566487554, 45.44058437231618],
        [8.655168566487554, 45.050930258099605],
        [9.262163195393804, 45.050930258099605],
        [9.262163195393804, 45.44058437231618]]], None, False)

aoi_coastal = ee.Geometry.Polygon(
    [[[11.93553335413123, 45.13033752718961],
        [11.93553335413123, 44.74440638418949],
        [12.585100004521856, 44.74440638418949],
        [12.585100004521856, 45.13033752718961]]], None, False)

aoi = aoi_coastal.union(aoi_inland, ee.ErrorMargin(100))

aoi = ee.Geometry.MultiPolygon(
    [[[[8.285629112226554, 45.80507095444258],
        [8.285629112226554, 44.96402898924986],
        [9.543563682539054, 44.96402898924986],
        [9.543563682539054, 45.80507095444258]]],
        [[[11.268417198164054, 45.49981021551116],
        [11.268417198164054, 44.56034606150915],
        [12.581283409101554, 44.56034606150915],
        [12.581283409101554, 45.49981021551116]]]], None, False)


FAO = ee.FeatureCollection("FAO/GAUL_SIMPLIFIED_500m/2015/level0")
country = FAO.filter(ee.Filter.inList("ADM0_NAME", [country_name.capitalize()]))
cells = cell_20km.filterBounds(country).filterBounds(aoi)
cell_names = cells.aggregate_array("name").getInfo()

print(f"number of cells: {len(cell_names)}")

# for cell_name in cell_names:
for cell_name in ["183U_18R"]:
    print(cell_name)
    
    cell = cell_20km.filter(ee.Filter.eq("name", cell_name)).first()
    aoi = cell.geometry().buffer(640).bounds()
    
    # image = get_feature(aoi, feature_name=feature_name)
    image, bandList = get_features(country_name=country_name, feature_name=feature_name, aoi=aoi, label_band=None)
    

    if True:
        # Export the image to Google Cloud Storage
        task = ee.batch.Export.image.toCloudStorage(
            image=image,
            description=f"{cell_name}_stat",
            bucket="gww-dk",  # Replace with your GCS bucket name
            fileNamePrefix=f"{country_name}/infer_tiles_{feature_name}/{cell_name}",
            region=aoi,
            scale=10,
            crs=cell.get("epsg").getInfo(),
            maxPixels=1e13,
        )

        # Start the task
        task.start()