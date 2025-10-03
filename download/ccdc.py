
import pandas as pd
import numpy as np
# from prettyprinter import pprint
import math
import ee

CCDC = ee.ImageCollection('projects/global-wetland-watch/assets/features/ccdc')\
        .merge(ee.ImageCollection('projects/unep-sdg661/GWW/ccdc'))
        
# landMask = ee.Image('COPERNICUS/Landcover/100m/Proba-V-C3/Global/2019').select('discrete_classification').neq(200)
world_cover = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map').int8().rename('world_cover')


def maskL8sr(image):
    # Bit 0 - Fill
    # Bit 1 - Dilated Cloud
    # Bit 2 - Cirrus
    # Bit 3 - Cloud
    # Bit 4 - Cloud Shadow

    # Bitwise representation of QA_PIXEL flags
    qaMask = image.select('QA_PIXEL').bitwiseAnd(int('11111', 2)).eq(0)
    saturationMask = image.select('QA_RADSAT').eq(0)

    # Apply the scaling factors to the appropriate bands
    opticalBands = image.select('SR_B.*').multiply(0.0000275).add(-0.2)
    thermalBands = image.select('ST_B.*').multiply(0.00341802).add(149.0)

    # Replace the original bands with the scaled ones and apply the masks
    return (image.addBands(opticalBands, None, True)
                .addBands(thermalBands, None, True)
                .updateMask(qaMask)
                .updateMask(saturationMask))

# /** Calculate Phase Based on Flatten CCDC Coefficients **/
def ccdc_phase(ccdc_seg):
    def iterate_function(name, result):
        name = ee.String(name)
        flatten_coefs = flatten_segment(ccdc_seg.select(name))

        # tan(\theta) = COS / SIN, where COS and SIN denote the coeficients of cos(2*\pi*x) and sin(2*\pi*x), respectively
        # tan(x) = a2/a3 => x = arctan(a2/a3) => x= a3.atan2(a2)
        phase = flatten_coefs.select(".*_SIN.*").atan2(flatten_coefs.select(".*_COS.*")).regexpRename('_coefs_SIN', '_phase')
        # phase = flatten_coefs.select(name.cat('_3')).atan2(flatten_coefs.select(name.cat('_2'))).regexpRename('_coefs_2', '_phase')
        # phase2 = flatten_coefs.select(name.cat('_5')).atan2(flatten_coefs.select(name.cat('_4'))).regexpRename('_coefs_4', '_phase2')
        # phase3 = flatten_coefs.select(name.cat('_7')).atan2(flatten_coefs.select(name.cat('_6'))).regexpRename('_coefs_6', '_phase3')
        return ee.Image(result).addBands(phase)

    result = ccdc_seg.select('.*coefs').bandNames().iterate(iterate_function, ee.Image().select())
    return ee.Image(result)


def ccdcStats(t, ccdc_seg):
    # do a 1-year range
    start = ee.Number(t).subtract(0.5)
    end = ee.Number(t).add(0.5)
    seq = ee.List.sequence(start, end, 0.05)
    
    synth_collection = seq.map(lambda n: syntheticImage(ee.Number(n), ccdc_seg))
    synth_collection = ee.ImageCollection(synth_collection)

    # mean = synth_collection.mean()
    mean = synth_collection.reduce(ee.Reducer.mean())
    minmax = synth_collection.reduce(ee.Reducer.minMax())
    amp_names = mean.bandNames().map(lambda i: ee.String(i).replace('_mean', '_amp'))
    amp = minmax.select(".*max").subtract(minmax.select(".*min")).select(minmax.select(".*max").bandNames(), amp_names)

    rmse = ccdc_seg.select('.*_rmse').arrayGet(0)

    # coefficients ["INTP", "SLP", "COS", "SIN", "COS2", "SIN2", "COS3", "SIN3", "RMSE"]
    # slope = ccdc_seg.select('.*coefs').arrayGet([0, 1]).regexpRename('_coefs', '_slope')
    
    return rmse.addBands([mean, minmax, amp])




def getCcdcFit(time, ccdc):
    c = ee.ImageCollection(ccdc).mosaic()
    segment = dateToSegment(time, c)
    return c.arraySlice(0, segment, segment.add(1))

def dateToSegment(t, ccdc):
    tStart = ee.Image(ccdc.select('tStart'))
    tEnd = ee.Image(ccdc.select('tEnd'))
    segment = tStart.lte(t).And(tEnd.gte(t)).arrayArgmax().arrayGet([0])
    last_seg = tEnd.arrayArgmax().arrayGet([0])
    replacement = segment.where(tEnd.arrayGet([-1]).lte(t), last_seg)
    return replacement

def syntheticImage(t, ccdc):
    t = ee.Number(t)
    coefs = getCcdcFit(t, ccdc).select('.*_coefs')
    names = coefs.bandNames().map(lambda name: [ee.String(name).split("_").get(0)])
    w = t.multiply(ee.Number(math.pi).multiply(2))
    ts = ee.Array([[1, t, w.cos(), w.sin(), w.multiply(2).cos(), w.multiply(2).sin(), w.multiply(3).cos(), w.multiply(3).sin()]])
    image = coefs.multiply(ts).arrayReduce(ee.Reducer.sum(), [1]).arrayProject([0]).arrayGet([0]).rename(names.flatten())
    year = t.floor()
    date = ee.Date.fromYMD(year, 1, 1).advance(t.subtract(year), 'year')
    return image.set('system:time_start', date.millis())

def flatten_segment(segment):
    # This function is used to flatten CCDC segment coefs array into multiple bands in a single ee.Image
    # e.g., B2_coefs [Array: 1x8] -> B2_coefs_[0-7], denoting the 8 coeficients for CCDC model
    # INTP (intercept), Slope, COS, SIN, COS2, SIN2, COS3, SIN3'
    coefs_names = ee.List(["INTP", "SLP", "COS", "SIN", "COS2", "SIN2", "COS3", "SIN3"])

    numbers = ee.List.sequence(0, 7).map(lambda n: coefs_names.get(n)) #ee.Number(n).int().format()
    result = segment.select('.*_coefs').bandNames().iterate(
        lambda name, result: ee.Image(result).addBands(segment.select([name]).arrayFlatten([[name], numbers])), ee.Image().select()
    )
    return ee.Image(result)

# Convert Millis into the fraction of year: 2020-07-01 -> 2020.5
def ms_to_foY(t):
    date = ee.Date(t)
    dayOfYear = date.getRelative('day', 'year')
    year = date.get('year')
    year_str = year.format()
    isLeapYear = ee.Date.parse('YYYY', year_str).advance(1, 'year').difference(ee.Date.parse('YYYY', year_str), 'day').eq(366)
    daysInYear = ee.Algorithms.If(isLeapYear, 366, 365)
    fractionOfYear = dayOfYear.divide(daysInYear)
    return ee.Number(year).add(fractionOfYear)


def get_preprocessed_Sentinel2(params):
    maskCloud = params['maskCloud']
    start_date = params['start_date']
    end_date = params['end_date']
    region = params['region']
    
    s2_harmonized = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').select(['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'])
    csPlus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
    
    QA_BAND = 'cs_cdf'
    s2_linked = s2_harmonized.filterDate(start_date, end_date).filterBounds(region).linkCollection(csPlus, [QA_BAND])
    # .map(lambda img: ee.Image(img).addBands(csPlus.filterBounds(region).filterDate(start_date, end_date).mean().select(QA_BAND)))
    
    if maskCloud:
        s2_linked = s2_linked.map(lambda img: img.updateMask(img.select(QA_BAND).gte(0.6)))
        
    def add_normalizedDiff(img):
        # ndvi = img.normalizedDifference(['B8', 'B4']).rename('ndvi')
        # ndwi = img.normalizedDifference(['B3', 'B8']).rename('ndwi')

        ndvi = img.expression('float(b("B8") - b("B4")) / (b("B8") + b("B4"))').rename('ndvi').float().unitScale(-1,1)
        ndwi = img.expression('float(b("B3") - b("B8")) / (b("B3") + b("B8"))').rename('ndwi').float().unitScale(-1,1)
        stack = img.select("B.*").divide(5000).addBands(ndvi).addBands(ndwi)
        water = stack.expression('1 / (1 + exp(- (0.133 + (-5.92 * b("ndvi")) + (14.82 * b("ndwi")))))').rename('water').float()

        return ee.Image(stack.addBands(water).copyProperties(img, img.propertyNames()))
    
    return s2_linked.map(add_normalizedDiff)




def add_ccdc_lambda(sensor, lambda_key, region=None):
    ccdc_local = ee.ImageCollection('projects/unep-sdg661/GWW/ccdc').filter(ee.Filter.eq('sensor', sensor))
    if region is not None: ccdc_local = ccdc_local.filterBounds(region)

    lambda_dict = {
        # Sentinel-2
        'l005': 0.005,
        'l010': 0.010,
        'l025': 0.025,
        'l050': 0.050,

        # Sentinel-1
        'l200': 0.2,
        'l300': 0.3,
        'l500': 0.5,
        'l1000': 1,
    }
    lambda_value = lambda_dict[lambda_key]
    
    def process_img(img):
        n = ms_to_foY(img.date().millis())
        ccdc_lambda = ccdc_local.filter(ee.Filter.eq('lambda', lambda_value))
        syn_img = syntheticImage(n, ccdc_lambda)
        syn_img = add_band_postfix(syn_img, lambda_key)
        return ee.Image(img.toFloat().addBands(syn_img)
                            # .copyProperties(img, img.propertyNames())
                            .set('FoY', n)
                        )
    
    return process_img


def add_band_postfix(img, postfix):
    old_band_names = img.bandNames()
    new_band_names = old_band_names.map(lambda band_name: ee.String(band_name).cat('_').cat(postfix))
    return img.select(old_band_names).rename(new_band_names)


def add_landsat_ccdc(postfix, region=None):
    ccdc_landsat = ee.ImageCollection("GOOGLE/GLOBAL_CCDC/V1")
    if region is not None: ccdc_landsat = ccdc_landsat.filterBounds(region)

    def process_img(img):
        n = ms_to_foY(img.date())  # Assuming ms_to_foY is defined
        
        img = (img.toFloat().select(['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7', 'ST_B10'])
                           .rename(['BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2', 'TEMP'])
            )
        
        # Assuming syntheticImage and ccdc_landsat are defined
        syn_img = syntheticImage(ee.Number(n), ccdc_landsat)  # ccdc_landsat should be defined elsewhere
        nbr = img.normalizedDifference(['NIR', 'SWIR2']).rename('NBR')
        ndvi = img.normalizedDifference(['NIR', 'RED']).rename('NDVI')
        
        nbr_ccdc = syn_img.normalizedDifference(['NIR', 'SWIR2']).rename('NBR')
        ndvi_ccdc = syn_img.normalizedDifference(['NIR', 'RED']).rename('NDVI')
        
        img_with_ccdc = img.addBands(syn_img.addBands(nbr).addBands(ndvi))
        img_with_ccdc_and_postfix = add_band_postfix(img_with_ccdc.addBands(nbr_ccdc).addBands(ndvi_ccdc), postfix)
        
        return img_with_ccdc_and_postfix.set('FoY', n)
    
    return process_img


# /*
#   This function is used to obtain raw CCDC coeficients and stats (rmse, min, max, mean).
#   @params.ccdc: input ccdc parameters, use this by default if available
#   @params.sensor: specify sensor parameter
#   @params.lambda: specify lambda parameter
#   @params.t: specify the time t to obtain the corresponding coefs and stats 
#   Return: Stacked features
#   example: 
#     get_coefs_and_stats({ccdc: ccdc (ee.ImageCollection), t: t (ms)}) or 
#     get_coefs_and_stats({sensor: 's1', lambda: 0.3, t: t (ms)})
# */
def get_coefs_stats_phase(params):
    if 'ccdc' in params:
        ccdc = params['ccdc']
        # print("input ccdc (get_coefs_and_stats)!")
    else:
        sensor = params['sensor']
        lambda_val = params['lambda']
        print(f"sensor: {sensor}, lambda = {lambda_val}")
        
        ccdc = (CCDC
                    .filter(ee.Filter.eq('sensor', sensor))
                    .filter(ee.Filter.eq('lambda', lambda_val))
                    .mosaic()
                )
          
  
    t = params['t']        
    ccdc_t = getCcdcFit(t, ccdc)
  
    stats = ccdcStats(t, ccdc_t)
    coefs = flatten_segment(ccdc_t).regexpRename("_coefs_", "_")
    phase = ccdc_phase(ccdc_t) # phase info can be derived from coefs, we don't have to export them.

    return ee.Image(coefs).addBands([stats, phase])

# /*
#   This function is used to fetch seasonal synthetic images in April, July, and Oct.
#   @params.ccdc: input ccdc parameters, use this by default if available
#   @params.sensor: specify sensor parameter
#   @params.lambda: specify lambda parameter
#   @params.year: specify year for fetching seasonal synthetic images
#   Return: Stacked seasonal synthetic images
# */
def get_seasonal_synImgs(params):
    if 'ccdc' in params:
        ccdc = params['ccdc']
        # print("input ccdc (get_seasonal_synImgs)!")

    else:
        sensor = params['sensor']
        lambda_val = params['lambda']
        print(f"sensor: {sensor}, lambda = {lambda_val}")
        
        ccdc = (
            ee.ImageCollection('projects/unep-sdg661/GWW/ccdc')
            .filter(ee.Filter.eq('sensor', sensor))
            .filter(ee.Filter.eq('lambda', lambda_val))
            .mosaic()
        )
    
    year = params['year']
  
    synIm_0401 = syntheticImage(ms_to_foY(f"{year}-04-01"), ccdc)  # syntheticImage function should be defined
    synIm_0701 = syntheticImage(ms_to_foY(f"{year}-07-01"), ccdc)
    synIm_1001 = syntheticImage(ms_to_foY(f"{year}-10-01"), ccdc)
  
    synIm_0401 = add_band_postfix(synIm_0401, 'apr')
    synIm_0701 = add_band_postfix(synIm_0701, 'jul')
    synIm_1001 = add_band_postfix(synIm_1001, 'oct')
  
    return ee.Image(synIm_0401).addBands([synIm_0701, synIm_1001])


def rename_band_names(img=ee.Image(), prefix='', postfix=''):
    bandNames_new = img.bandNames().map(lambda x: ee.String(prefix).cat(x).cat(postfix))
    return img.rename(bandNames_new)


def tide_composites(collection, filter):
    # cs7 = ee.Filter.eq('cs', 0.7) 
    cs55 = ee.Filter.eq('cs', 0.55)
    cs35 = ee.Filter.eq('cs', 0.35)
    
    # c_7 = collection.filter([filter, cs7]).mean()
    c_55 = collection.filter([filter, cs55]).mean()
    c_35 = collection.filter([filter, cs35]).mean()
    #   c = c_7.updateMask(c_7.select('count').gte(3))
    c = c_55.updateMask(c_55.select('count').gte(3)).unmask(c_35)
    return c



def dilate(img, distance):
    d = (img.fastDistanceTransform(64).sqrt().multiply(ee.Image.pixelArea().sqrt()))
    return d.lt(distance)


""" Italy wetland labels (remapped) """
# https://code.earthengine.google.com/f573a909e7dac34f1863c766a6d2dc1a?hideCode=true
# var wetland_label_Dan = final.select(0).remap(
#       [0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 16, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33],
#       [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 34]
#     )
def refine_Italy_labels(wetland_labels, t=2022.6):
    landCover = ee.Image('COPERNICUS/CORINE/V20/100m/2018').select('landcover')
    world_cover = ee.ImageCollection('ESA/WorldCover/v200').first()
    hand_1000 = (ee.ImageCollection("projects/global-wetland-watch/assets/preview/HAND")
                    .filter(ee.Filter.eq("product", "hand_1000")).mosaic().multiply(0.1)
        )

    # s2 = CCDC.filter([ee.Filter.eq('sensor', 's2-sr'), ee.Filter.stringContains('system:index', 'l005-v2')]).mosaic()
    # s2_clouds = CCDC.filter([ee.Filter.stringContains('system:index', 'cloudfill')]).mosaic()
    # s2 = s2.unmask(s2_clouds)
    # s2_synth = ccdcStats(t, s2)

    mask_ndvi = world_cover.eq(10).And(hand_1000.lt(50))
    
    RipCoast = ee.Image("projects/global-wetland-watch/assets/RipCoast_mask_Europe_byte_COG")
    forested_wetlands = RipCoast.where(landCover.eq(421), 0)
    dist2RipCoast = forested_wetlands.fastDistanceTransform(100, 'pixels', 'manhattan')
    forested_wetlands = mask_ndvi.And(dist2RipCoast.lt(10).And(hand_1000.lt(50))).And(wetland_labels.eq(12).selfMask())

    # class_index 255 denotes pixels we are not sure whether they are forested wetands or upland forests.
    forested_wetlands_1km = mask_ndvi.And(dist2RipCoast.lt(100)).multiply(255).where(forested_wetlands, 12).selfMask()

    # cleaned rice
    rice_cleaned = wetland_labels.eq(16).And(landCover.eq(213)).selfMask()
    rice_fp = wetland_labels.eq(16).selfMask().And(rice_cleaned.unmask(0).eq(0)).eq(1).selfMask()

    wetland_labels = wetland_labels.unmask(1000).where(forested_wetlands_1km.gt(0), forested_wetlands_1km).where(rice_fp, 1000)
    wetland_labels = wetland_labels.mask(wetland_labels.lt(1000))

    return wetland_labels


def get_wetland_labels(country='Colombia'):
    # gee: https://code.earthengine.google.com/d609adec3aff918be01203efe6ffbbf2?hideCode=true
    # Coastal data
    lowtide = ee.ImageCollection('projects/global-wetland-watch/assets/coastal/low-tide')
    hightide = ee.ImageCollection('projects/global-wetland-watch/assets/coastal/high-tide')
    intertidal = ee.ImageCollection('projects/global-wetland-watch/assets/coastal/intertidal') \
        .select(['intertidal', 'imageCount'])

    # Define filters
    # long_ts = ee.Filter([ee.Filter.eq('start', 2017), ee.Filter.eq('end', 2022)])
    p1 = ee.Filter([ee.Filter.eq('start', 2017), ee.Filter.eq('end', 2019)])
    p2 = ee.Filter([ee.Filter.eq('start', 2020), ee.Filter.eq('end', 2022)])

    # Generate tide composites
    ht2 = tide_composites(hightide, p2)
    lt2 = tide_composites(lowtide, p2)
    dif2 = ht2.subtract(lt2)

    # Filter intertidal data
    int_lt2 = intertidal.filter(ee.Filter.And(p2, ee.Filter.eq('tide_filter', 'true'))).mean().selfMask()
    int_at2 = intertidal.filter(ee.Filter.And(p2, ee.Filter.eq('tide_filter', 'false'))).mean().selfMask()

    low_tide_img = rename_band_names(lt2, prefix='lt_')
    high_tide_img = rename_band_names(ht2, prefix='ht_')

    # Water Data
    water_col = ee.ImageCollection('projects/global-wetland-watch/assets/features/water') \
        .merge(ee.ImageCollection('projects/global-wetland-watch/assets/preview/water'))

    builtChar = ee.Image("JRC/GHSL/P2023A/GHS_BUILT_C/2018").select('built_characteristics')
    urbanMask = ee.Image("JRC/GHSL/P2023A/GHS_BUILT_S_10m/2018").gt(0).reduce(ee.Reducer.anyNonZero()) \
        .Or(builtChar.gte(5)).Not()

    all_water = water_col.map(lambda i: i.select("water.*").gt(70)
                              .reduce(ee.Reducer.sum()).rename('sum')
                              .addBands(i.select("water.*").gt(70).reduce(ee.Reducer.count()).rename('count')))
    
    all_water_sum = all_water.select('sum').sum()
    all_water_count = all_water.select('count').sum()
    all_water_swf = all_water_sum.divide(all_water_count).multiply(100).byte()
    intertidal_freq = int_at2.select('intertidal')
    
    """ final label V2: Merged Predictions from costal and inland RFs """
    # water_mask = coastal.select(1).unmask(inland.select(1)).rename('wetland_probability')
    riverine2 = (
            ee.ImageCollection('projects/global-wetland-watch/assets/results/riverine')
                  .filter(ee.Filter.stringContains('system:index', 'clf10-v5'))
            # ee.ImageCollection('projects/unep-sdg661/GWW/riverine-edits')
            .map(lambda f: f.rename('water'))
            .mosaic().add(20)
            .rename('classification')
        )
    
    # riverine2 = riverine2.addBands([water_mask, ee.Image().rename('class_probability')]).updateMask(all_water_swf.gt(0))#//.updateMask(water_mask.gt(60))//.or(riverine.eq(27))) 
    riverine2 = riverine2.remap([21,22,23,24,25,26,27,28,29,30,31,32], [21,22,23,25,26,27,28,29,30,31,32,33])
    
    def cast_band(img): return img.addBands(img.select('wetland_probability').toShort(), None, True)
    final = ee.ImageCollection('projects/unep-sdg661/GWW/final').map(cast_band)#.mosaic()

    final = (final.filter(ee.Filter.stringContains('system:index', 'ANZ').Not())
                .map(lambda i: i.select(0).where(i.select(0).eq(30), 29).addBands(i.select([1,2])))
                .merge(final.filter(ee.Filter.stringContains('system:index', 'ANZ')))
                .mosaic()
        )


    intertidal_mask = final.select(0).remap([0,1,2,3,4,5,13], [1,1,1,1,1,1,1])
    intertidal_mask = dilate(intertidal_mask, 100).And(final.select(1).mask()) # dilate by 100m.
    int_at2 = int_at2.updateMask(intertidal_mask).selfMask()
    int_at2_alpha = int_at2.select('intertidal').unitScale(0,20).clamp(0,1)
    int_at2 = int_at2.mask(int_at2_alpha)

    wetland_label = final.select('wetland_classification').int().rename('wetland_label')

    if 'italy' == country.lower():
        wetland_label = refine_Italy_labels(wetland_label, t=2022.6)
        
    # 1 - sandy shoreline
    wetland_label = wetland_label.remap(
        [0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 16, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 255],
        [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 34, 35]
    )

    if 'colombia' == country.lower():
        colombia_poly_raster = ee.Image("projects/global-wetland-watch/assets/labels/COL/top25_label_by_COD_DEF").add(1)
        colombia_mask = colombia_poly_raster.gt(0).And(world_cover.eq(10)).unmask().Or(wetland_label.gt(0).unmask()).selfMask();
        wetland_label = colombia_mask.where(colombia_mask, 35).where(wetland_label.gt(0), wetland_label)

    wetland_label = wetland_label.unmask(0).rename('wetland_label')
    return wetland_label, intertidal_freq, low_tide_img, high_tide_img


def get_fused_label(country='Italy'):
    """ 
    Generate the fused label of world cover and wetland labels that merges coastal and inland labels, intertidal frequency, low and high-tide Sentinel-2 images 
    Args:
        country (str): specify country name
        
    Returns:
        fused_label (ee.Image)
    """
    
    wetland_label, intertidal_freq, low_tide_img, high_tide_img = get_wetland_labels(country=country)
        
    if 'algeria' == country.lower(): # Algeria (IUCN)
        print("------------------ Algeria (Ramsar to IUCN) ---------------------")
        uni_labels = [11,   13,   14,   21,   22,   31,   32,   33,  121,  122,  124,
                131,  212,  231,  411,  421,  422,  511, 1311, 2313, 3112, 3311,
                4114, 4115, 5123, 5124, 5130, 5132]
        
        wetland_label = ee.ImageCollection("projects/global-wetland-watch/assets/labels/Africa/Algeria").mosaic() # .map(function(img){return img.reproject({crs: "EPSG:4326", scale: 10})})
        wetland_label = wetland_label.remap(uni_labels, uni_labels, 0).rename('wetland_label') # only keep wanted values, map the rest into 0.
        fused_label = world_cover.updateMask(world_cover.neq(80)).add(100).unmask(35).where(wetland_label.gt(0), wetland_label).rename('fused_label')
        
    else:
        fused_label = world_cover.updateMask(world_cover.neq(80)).add(100).unmask(35).where(wetland_label.gt(0), wetland_label) # 180: Ocean, 1-34: wetlands
        
        #TODO: For stratification, we need to consider whether we treat Ocean as wetland classes or not since it affects the allocation of points
        # 180 -> 27: Ocean was mapped into 27
        # fused_label = fused_label.where(fused_label.eq(180), 27)
        fused_label = fused_label.rename('fused_label').int()
        
    return fused_label


""" Stack features from various sources """
# ccdc versions check: https://code.earthengine.google.com/a45608159cea6c0d97709c12393848ff
def stack_features(check_date="2022-07-01", aoi=None):
    # print(f"stack_features: check_date={check_date}, version={version}")

    year = check_date[:4]
    t = ms_to_foY(ee.Date(check_date).millis()) # Fraction of Year (FoY)

    """ Sentinel-2 """
    # S2 GEE: https://code.earthengine.google.com/eed076bab9c249329760ed45266a006a
    # print("---------------> Sentinel-2 <-----------------")
    # v1: sensor = 's2-sr', lambda = 0.005, system:index = 'l005-v2'
    # v2: sensor = 's2-sr', lambda = 0.005, system:index !='l005-v2'
    # v3: sensor = 'hls', lambda = 0.01, minObs = 4
    
    # ccdc_s2 = ee.ImageCollection("GOOGLE/GLOBAL_CCDC/V1")   # Google Landsat CCDC
    ccdc_s2 = CCDC.filter(ee.Filter([ ee.Filter.eq('sensor', 's2-sr'), 
                    ee.Filter.eq('lambda', 0.005), 
                    ee.Filter.stringContains('system:index', 'l005-v2')
                ])) # Sentinel-2 or HLS CCDC

    if aoi is not None: ccdc_s2 = ccdc_s2.filterBounds(aoi)
    ccdc_s2 = ccdc_s2.mosaic() 

    stack_s2 = get_coefs_stats_phase({'ccdc': ccdc_s2, 't': t})
    synImg_s2_seasonal = get_seasonal_synImgs({'ccdc': ccdc_s2, 'year': year})


    """ Sentinel-1 """
    # print("---------------> Sentinel-1 <-----------------")
    # v1: sensor = 's1', lambda = 0.2
    # v2: sensor = 's1', lambda = 0.3
    # v3: sensor = 's1', lambda = 1.0

    ccdc_s1 = CCDC.filter(ee.Filter([
                ee.Filter.eq('sensor', 's1'), 
                ee.Filter.eq('lambda', 0.3)
            ]))
    
    if aoi is not None: ccdc_s1 = ccdc_s1.filterBounds(aoi)
    ccdc_s1 = ccdc_s1.mosaic() 

    stack_s1 = get_coefs_stats_phase({'ccdc': ccdc_s1, 't': t})
    synImg_s1_seasonal = get_seasonal_synImgs({'ccdc': ccdc_s1, 'year': year})

    # pprint(stack_s1.bandNames().getInfo())

    """ PALSAR-2 Scansar """
    # v1: sensor = 'scansar', lambda = 0.3
    # v2: sensor = 'scansar', lambda = 0.5   
    # v3: sensor = 'scansar', lambda = 0.2 
      
    ccdc_ss = CCDC.filter([ ee.Filter.eq('sensor', 'scansar'), 
                        ee.Filter.eq('lambda', 0.3), 
                        ee.Filter.stringContains('system:index', 'v3'), 
                    ])
    if aoi is not None: ccdc_ss = ccdc_ss.filterBounds(aoi)
    ccdc_ss = ccdc_ss.mosaic() 

    stack_ss = get_coefs_stats_phase({'ccdc': ccdc_ss, 't': t})
    synImg_ss_seasonal = get_seasonal_synImgs({'ccdc': ccdc_ss, 'year': year})


    # ===========================> Topography-based Features <===========================
    topo = topo_features()



    # ===========================> Climate related Features <===========================
    canopy_height = ee.Image('users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1').unmask().rename('canopy_height')
    canopy_height_std = ee.Image('users/nlang/ETH_GlobalCanopyHeightSD_2020_10m_v1').rename('canopy_height_std')

    # Ecoregion
    ecoregion = ee.FeatureCollection("RESOLVE/ECOREGIONS/2017").reduceToImage(
        properties=['ECO_ID'], reducer=ee.Reducer.first()).rename('ECO_ID')

    biome = ee.FeatureCollection("RESOLVE/ECOREGIONS/2017").reduceToImage(
        properties=['BIOME_NUM'], reducer=ee.Reducer.first()).rename('BIOME_NUM')


    """ merged coastal and inland labels, intertidal frequency, low and high-tide Sentinel-2 images """
    wetland_label, intertidal_freq, low_tide_img, high_tide_img = get_wetland_labels(country='Italy')

    """ remove landMask """
    # landMask = ee.Image('COPERNICUS/Landcover/100m/Proba-V-C3/Global/2019').select('discrete_classification').neq(200)
    # world_cover = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map').mask(landMask).int8().rename('world_cover')
    # GWL_FCS30 = ee.ImageCollection("projects/global-wetland-watch/assets/labels/global/GWL_FCS30_2020").mosaic().int().rename('GWL_FCS30')

    world_cover = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map').int8().rename('world_cover')

    if True: # Dan's labels
        fused_label = world_cover.add(100).where(wetland_label.gte(0), wetland_label)
        # fused_label = fused_label.where(world_cover.eq(26), 180).rename('fused_label').int()
        fused_label = fused_label.rename('fused_label').int()
    
    else: # Algeria (IUCN)
        print("------------------ Algeria (IUCN) ---------------------")
        wetland_label = ee.ImageCollection("projects/global-wetland-watch/assets/labels/Africa/Algeria").mosaic() # .map(function(img){return img.reproject({crs: "EPSG:4326", scale: 10})})
        wetland_label = wetland_label.remap(uni_labels, uni_labels, 0).rename('wetland_label')
        fused_label = world_cover.where(wetland_label.gt(0), wetland_label).rename('fused_label')


    # """ Surface Water Frequency """
    # from download.swf import get_swf
    # monthly_swf, flood_freq = get_swf()

    # """ rescale bands """
    # synImg_s2_seasonal = synImg_s2_seasonal.multiply(1e4)
    # synImg_s1_seasonal = synImg_s1_seasonal.unitScale(-30, 5).multiply(1e4)
    # synImg_ss_seasonal = synImg_ss_seasonal.unitScale(-30, 5).multiply(1e4)

    """ stack all feature into a single image """
    # rename water and water_coefs band names for Sentinel-1
    stack = (world_cover.int().addBands([stack_s2, stack_s1, stack_ss])
                .addBands([synImg_s2_seasonal, synImg_s1_seasonal, synImg_ss_seasonal]) #synthetic images in April, July, and October
                .regexpRename("_1_1", "_ss") #rename some Scansar bands
                .regexpRename("_1", "_s1") #rename some Sentinel-1 bands
                .addBands([
                    ecoregion, biome, 
                    canopy_height, canopy_height_std,  #canopy height features
                    
                    # monthly_swf, flood_freq, # surface water frequency
                    low_tide_img, high_tide_img, intertidal_freq,    
                    topo, # topo features
                    
                    # GWL_FCS30, 
                    wetland_label, world_cover, fused_label
                    
                    # tipo_raster, wetland_potential,
                    # wetland_mask, COD_DEF, wetland_label, fused_label_raw, fused_label, #labels
                    # chirps_yearly_precip, era5_yearly_precip, #ecoregion, biome, chirps, era5
                    
                ]).set('system:time_start', ee.Date(check_date).millis())
            )

    return stack
    # return stack_s2



def topo_features():
    
    # Digital Elevation Model
    dem = (ee.ImageCollection("COPERNICUS/DEM/GLO30")
            .select('DEM').mosaic().rename('elevation')
            .setDefaultProjection(crs="EPSG:4326", scale=30)
    )

    # Calculate Terrain Based on DEM: slope, aspect, hillshade
    # Terrain: https://code.earthengine.google.com/2e0a145c5bb298add69e97ed24854db3
    terrain = ee.Algorithms.Terrain(dem)
            
    # Topographic Wetness Index (TWI)
    # flowAccumulation = ee.Image('WWF/HydroSHEDS/15ACC').select('b1')
    flowAccumulation = ee.Image('MERIT/Hydro/v1_0_1').select('upg') # MERIT Hydro 90m
    slope = ee.Terrain.slope(dem).multiply(math.pi / 180)
    tan_slp = slope.tan().add(0.0001)


    # TWI in GEE: https://code.earthengine.google.com/6a6fe13b31239d7b9b76224b5445b81d
    twi = flowAccumulation.divide(tan_slp).log().rename('twi')#.setDefaultProjection(crs="EPSG:4326", scale=10)
    # Map.addLayer(twi, {'min':0, 'max':20, 'palette':['blue', 'white', 'green']}, 'twi')

    # HAND Product 30m
    hand30_1000 = ee.Image("users/gena/GlobalHAND/30m/hand-1000").rename('hand30_100')
    hand30_100 = ee.ImageCollection("users/gena/global-hand/hand-100").mosaic().rename('hand30_1000')

    # GWW HAND
    # gww_hand = ee.ImageCollection("projects/global-wetland-watch/assets/features/hand")
    gww_hand = ee.ImageCollection("projects/global-wetland-watch/assets/preview/HAND")
    gww_hand_100 = gww_hand.filter(ee.Filter.eq("product", "hand_100")).mosaic().multiply(0.1).rename('gww_hand_100')
    gww_hand_1000 = gww_hand.filter(ee.Filter.eq("product", "hand_1000")).mosaic().multiply(0.1).rename('gww_hand_1000')
    gww_hand_100K = gww_hand.filter(ee.Filter.eq("product", "hand_100000")).mosaic().multiply(0.1).rename('gww_hand_100K')

    return  terrain.addBands([
                twi.unmask(0), 
                hand30_1000.unmask(0), 
                hand30_100.unmask(0), #topography-based features
                gww_hand_100.unmask(0), 
                gww_hand_1000.unmask(0), 
                gww_hand_100K.unmask(0)
        ])                   


# TODO: ipygee not working, need to fix here
# /** boxplot time series **/
def chart_boxplot_time_series_cmp(imgCol, region, band1, band2):
    imgCol = imgCol.sort('FoY')
    # region = params['region']
    # band1 = params['band1']
    # band2 = params['band2']

    # Function to apply to each image
    def reduce_region(img):
        stats = img.reduceRegion(reducer=ee.Reducer.percentile([25, 50, 75]), geometry=region, scale=10, maxPixels=1e20)
        fraction_of_year = ms_to_foY(img.date())
        return {
            'Date': fraction_of_year,
            # 'Date': img.date().format(),

            band1 + '_p25': stats.get(band1 + '_p25'),
            band1 + '_p50': stats.get(band1 + '_p50'),
            band1 + '_p75': stats.get(band1 + '_p75'),

            band2 + '_p25': stats.get(band2 + '_p25'),
            band2 + '_p50': stats.get(band2 + '_p50'),
            band2 + '_p75': stats.get(band2 + '_p75'),
        }

    # Map over the image collection
    data = imgCol.map(lambda img: ee.Feature(None, reduce_region(img))).aggregate_array('properties').getInfo()

    # Convert to a Pandas DataFrame
    df = pd.DataFrame(data)

    # Now df can be used with seaborn or matplotlib for plotting
    return df


if __name__ == "__main__":

    check_date = '2020-07-01'
    stack = stack_features(check_date)
    print("stack: ", stack.bandNames().getInfo())