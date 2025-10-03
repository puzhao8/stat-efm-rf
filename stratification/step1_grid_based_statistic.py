
# GEE Stratification Grid: https://code.earthengine.google.com/c851d747db39f256640277ee2d073ed5?noload=1
# GEE Stratification Grid 10km https://code.earthengine.google.com/6b34b8b09340e27436a3b1a54b6fb7f3

#%%
import ee
import re
import geemap
import dask
import dask.dataframe as dd

import pandas as pd
from pathlib import Path
from retry import retry
from requests.exceptions import HTTPError 

ee.Initialize(project="dhi-wetlands-403206")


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
    
    # Iterate through each key in stats_dict and add it as a property to the grid feature
    # cell_with_properties = stats_dict.keys().iterate(set_properties, grid_feature)
    # wetland_class_values = [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 34, 35]
    # world_cover_values = [110, 120, 130, 140, 150, 160, 170, 180, 190, 195, 200] # non-wetland classes: 110, 120, 130, 140, 150, 160, 170,
    cell_with_properties = ee.List(wetland_class_values).cat(ee.List(world_cover_values)).iterate(set_properties_from_num, grid_feature) # wetland classes

    # print(stats_dict.keys().getInfo(), 'keys')
    # cell_with_properties = stats_dict.keys().iterate(set_properties, cell_with_properties)
    return ee.Feature(cell_with_properties)



@retry(HTTPError, tries=10, delay=2, max_delay=60)
def grid_statistic(row):
    g = ee_poly(row.geometry)

    grid_biome = handle_exception(ee.Number(BIOME.reduceRegion(ee.Reducer.mode(), g, 10).get('BIOME_NUM')))
    grid_ecoid = handle_exception(ee.Number(ECO_ID.reduceRegion(ee.Reducer.mode(), g, 10).get('ECO_ID')))
    # grid_wetland_label = handle_exception(ee.Number(wetland_label.reduceRegion(ee.Reducer.mode(), g, 10).get('wetland_label')))
    # grid_fused_label = handle_exception(ee.Number(fused_label.reduceRegion(ee.Reducer.mode(), g, 10).get('fused_label')))

    
    wetland_pixels = wetland_mask.reduceRegion(
        reducer = ee.Reducer.count(),
        geometry = g,
        scale = 10,
        maxPixels=10e20
    ).get('mask')

    grid_ratio = ee.Number(wetland_pixels).divide(PIXELS_PER_GRID).multiply(1e4).round().divide(100)
    grid_density = grid_ratio.gt(50).multiply(3).add(grid_ratio.lte(50).And(grid_ratio.gte(20)).multiply(2)).add(grid_ratio.lt(20).multiply(1))

    # 20km grid: 10% grids > 50,  40% grids in [10, 50], 50% grids < 10, 30% grids < 5   

    g = ee.Feature(g).set({
                  # 'system_index': ee.Feature(g).id(),
                  'idx': row.Index, 
                  'BIOME_NUM': grid_biome, 
                  'ECO_ID': grid_ecoid, 
                  'wetland_ratio': grid_ratio,
                  'ratio_level': grid_density, 
                  'cell_name': row.name,
                #   'wetland_label': grid_wetland_label,
                #   'fused_label': grid_fused_label
            })

    # grids = grids.map(set_system_index)

    # Apply the function to each feature in the grids FeatureCollection
    g = calculate_wetland_stats(g)

    return fc_to_gdf(ee.FeatureCollection([g]))

#%%

""" python -m stratification.step1_grid_based_statistic """
if __name__ == "__main__":
    
    #%%
    import multiprocessing
    multiprocessing.freeze_support()

    import io
    from dask.distributed import Client, LocalCluster
    cluster = LocalCluster(n_workers=8, threads_per_worker=4, dashboard_address=':38787')
    client = Client(cluster) # timeout

    #%%

    """ Configration """
    country_name = "Italy"  # Replace with your target country
    wetland_class_values = [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 34, 35]
    world_cover_values = [110, 120, 130, 140, 150, 160, 170, 180, 190, 195, 200] # non-wetland classes: 110, 120, 130, 140, 150, 160, 170,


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

    # # Fused label
    # # https://code.earthengine.google.com/6be35ffd7641b50c0895072ccd98cee0?hideCode=true
    # world_cover = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map') # Define the world cover dataset path
    # fused_label = world_cover.add(100).where(wetland_label.gte(0), wetland_label)
    # # fused_label = fused_label.where(world_cover.eq(26), 180).rename('fused_label').int()
    # fused_label = fused_label.rename('fused_label').int()



    # Grid generated by coveringGrid
    GRID_SIZE = 20000 # 20km
    SCALE = 10
    WIDTH = GRID_SIZE / SCALE
    PIXELS_PER_GRID = WIDTH * WIDTH


    #%%
    import pandas as pd
    import geopandas as gpd
    from shapely import wkt

    filename = f"{country_name}_grid_20km"

    country_grids = Path(f"outputs/outputs_grids/{filename}.csv")
    save_dir = Path(f"outputs/outputs_grids/{filename}")
    # delete_directory_contents(save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)

    if True or (not country_grids.exists()):

        # Load grid data from CSV
        try:
            grids_df = pd.read_csv("grids/MajorTOM_cell_20km.csv")
            grids_df['geometry'] = grids_df['geometry'].apply(wkt.loads)
            grids = gpd.GeoDataFrame(grids_df, geometry='geometry', crs="EPSG:4326")
        
        except Exception as e:
            raise ValueError(f"Error loading grid data: {e}")

        # Load country boundaries from Natural Earth dataset
        # world = gpd.read_file(gpd.datasets.get_path('naturalearth_lowres'))

        url10 = "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip"
        url50 = "https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip"
        world = gpd.read_file(url10)
        # world = gpd.read_file(gpd.datasets.get_path('naturalearth'))

        name_col = next(c for c in ["ADMIN", "NAME_LONG", "NAME", "name"] if c in world.columns)
        

        if "East_Africa" == country_name:
            east_africa_countries = ['Kenya', 'Uganda', 'Tanzania', 'Rwanda', 'Burundi']
            country = world[world['name'].isin(east_africa_countries)].copy()
            print(country)

            # For region with multiple countries, we need to check intersection with any country
            filtered_gdf = gpd.GeoDataFrame()
            for _, country_geom in country.iterrows():
                intersecting = grids[grids.intersects(country_geom.geometry)]
                filtered_gdf = pd.concat([filtered_gdf, intersecting])
            filtered_gdf = filtered_gdf.drop_duplicates()

        else: 
            # Select the specific country boundary
            country = world[world[name_col] == country_name]
            country_buffered = country.geometry.iloc[0]
            filtered_gdf = grids[grids.intersects(country_buffered)]

        # Verify country exists and is unique
        if len(country) < 1:
            raise ValueError(f"Country '{country_name}' not found or ambiguous")

        filtered_gdf = filtered_gdf.reset_index()
        filtered_gdf = filtered_gdf.rename(columns={'index': 'idx'})
        filtered_gdf.to_csv(country_grids, index=False)
        print(f"saved: {country_grids}, shape: {filtered_gdf.shape}")

    #%%

    import time
    time_start = time.time()

    pntfc = dd.read_csv(country_grids)
    print(f"pntfc shape: {pntfc.shape}")

    ddf = pntfc.repartition(npartitions=20)

    grids = ee.FeatureCollection("projects/global-wetland-watch/assets/grids/MajorTOM_cell_20km")
    # total_pixels_per_grid = wetland_mask.unmask().reduceRegion(
    #     reducer = ee.Reducer.sum(),
    #     geometry = grids.first().geometry(),
    #     scale = 10,
    #     maxPixels=10e18
    # ).get('mask')
    # print(f"total_pixels_per_grid: {total_pixels_per_grid.getInfo()}")

    def sample_partition(partition, partition_info):
        partition_number = partition_info["number"]
        save_url = save_dir / f"grid_partition_{partition_number}.csv"

        reinit_csv = True
        for row_idx, row in enumerate(partition.itertuples()):
            df = grid_statistic(row)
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

    ddf = dd.read_csv(save_dir / f"grid_partition_*.csv", 
                      on_bad_lines='skip', 
                      assume_missing=True) 
    
    df = ddf.compute()
    df = df.drop(columns='idx')
    df.reset_index().to_csv(f"outputs_V1/outputs_grids/{filename}_strata_4326.csv", index=False)
    



    #%%

    if False:
        import pandas as pd
        import geopandas as gpd

        aoi = gpd.read_file("outputs_grids/Colombia_boundary.geojson")
        df = pd.read_csv("outputs_grids/colombia_grid_10km_biome_density_indexing.csv")


        from shapely import wkt
        df['geometry'] = df['geometry'].apply(wkt.loads) # convert wkt into shapely polygon
        gdf = gpd.GeoDataFrame(df, geometry='geometry', crs='EPSG:4326')

        gdf = gdf[gdf.intersects(aoi.unary_union)].reset_index()
        
        # filtered_gdf.to_csv(f"outputs_grids/colombia_grid_10km.csv", index=False)
        #%%

        wetland_cols = [f'type_{i}' for i in range(0, 31)]
        nonwetland_cols = [f'type_{i}' for i in range(110, 170, 10)]
        
        gdf_sub = gdf[wetland_cols]
        
        gdf_sub.sum().plot(kind='bar', logy=True, figsize=(10,5))

        







