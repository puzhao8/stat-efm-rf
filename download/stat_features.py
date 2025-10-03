#GEE code: https://code.earthengine.google.com/2a18fe5e6caa272855a0f5bc156436c4
# Percentile 2-98: https://code.earthengine.google.com/0627cf2aef124355a74777dab4b1f4dd

import ee
ee.Initialize(opt_url='https://earthengine-highvolume.googleapis.com', project="dhi-wetlands-403206")

# Configs
CLOUDY_THD = 100  
CLEAR_THRESHOLD = 0.60
QA_BAND = 'cs_cdf'

def add_ndvi(img):
    return img.addBands(img.normalizedDifference(['B8', 'B4']).multiply(10000).toInt16().rename('NDVI'))

def add_ndwi(img):
    return img.addBands(img.normalizedDifference(['B3', 'B8']).multiply(10000).toInt16().rename('NDWI'))

def mask_edges(s2_img):
    return s2_img.updateMask(s2_img.select('B8A').mask().updateMask(s2_img.select('B9').mask())).copyProperties(s2_img)

def mask_cloud(img):
    return img.updateMask(img.select(QA_BAND).gte(CLEAR_THRESHOLD))



def get_s2_monthly_geomedian(year, month, roi):

    start_date = ee.Date.fromYMD(year, 1, 1)
    end_date = start_date.advance(1, 'year')
    
    s2_flt = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
              .filterBounds(roi)
              .filterDate(start_date, end_date)
              .filter(ee.Filter.calendarRange(month, month, 'month'))
              .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', CLOUDY_THD))
              .linkCollection(ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED'), [QA_BAND])
              .map(mask_cloud)
              .map(mask_edges)
              .map(add_ndvi)
              .map(add_ndwi))
    
    return s2_flt.select(['B2', 'B3', 'B4', 'B8', 'B11', 'B12', 'NDVI', 'NDWI']) \
                 .reduce(ee.Reducer.geometricMedian(8), 4).rename(['B2', 'B3', 'B4', 'B8', 'B11', 'B12', 'NDVI', 'NDWI']) \
                 .toInt16() \
                 .set({'year': year, 'month': month})


def get_s1_monthly_geomedian(year, month, roi): 
    start_date = ee.Date.fromYMD(year, 1, 1)
    end_date = start_date.advance(1, 'year')
    
    s1_flt = (ee.ImageCollection("COPERNICUS/S1_GRD")
                .filterBounds(roi)
                .filterDate(start_date, end_date)
                .filter(ee.Filter.calendarRange(month, month, 'month'))
                .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
                .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH')))
    
    return ee.Algorithms.If(
        s1_flt.size().gt(0),
        s1_flt.select(['VH', 'VV']).reduce(ee.Reducer.geometricMedian(2), 4).rename(['VH', 'VV']).multiply(100).toInt16().set({'year': year, 'month': month}),
        None
    )

def statistical_features(query_roi):
    years = ee.List([2021, 2022, 2023])
    months = ee.List.sequence(1, 12)
    
    # Process Sentinel-2 data
    s2_monthly = ee.ImageCollection.fromImages(
            years.map(lambda year: months.map(lambda month: get_s2_monthly_geomedian(year, month, query_roi))) \
            .flatten()
        )
    
    combinedReducer = ee.Reducer.percentile([2, 98], ['min', 'max']).combine(reducer2=ee.Reducer.stdDev(), sharedInputs=True)
    # combinedReducer = ee.Reducer.minMax().combine(reducer2=ee.Reducer.stdDev(), sharedInputs=True)
    s2_data = s2_monthly.reduce(combinedReducer).toInt16()

    # Process Sentinel-1 data
    s1_monthly = ee.ImageCollection.fromImages(
            years.map(lambda year: months.map(lambda month: get_s1_monthly_geomedian(year, month, query_roi))) 
            .flatten()
        )#.filter(ee.Filter.notNull(['VV']))
    
    # combinedReducer = ee.Reducer.minMax().combine(reducer2=ee.Reducer.stdDev(), sharedInputs=True)
    s1_data = s1_monthly.select(['VH', 'VV']).reduce(combinedReducer).toInt16()
    print(f"s1_data: {s1_data.bandNames().getInfo()}")
    
    # Combine Sentinel-2 and Sentinel-1 data
    s2s1_data = s2_data.addBands(s1_data)
    return s2s1_data

if __name__ == "__main__":
    
    aoi_colombia = ee.FeatureCollection("projects/global-wetland-watch/assets/eo4wi/aoi_Colombia")  
    roi = aoi_colombia.union()
    query_roi = roi.geometry().buffer(-5000).bounds()
    
    features = statistical_features(query_roi)
    bandNames = features.bandNames().getInfo()
    print(len(bandNames))
    print(bandNames)



