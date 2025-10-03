#%%

# This script is converted from gee code: 
# https://code.earthengine.google.com/a14990b69cd3b94ff0ff44d5f5d77d4c

import ee
ee.Initialize()


def calc_episodic(water_img):
  s2_swf = water_img.select('s2_swf').divide(100)
  s1_swf = water_img.select('s1_swf').divide(100)
  s2_count = water_img.select('s2_count')
  s1_count = water_img.select('s1_count')
  s2_water = s2_count.multiply(s2_swf).round()
  s1_water = s1_count.multiply(s1_swf).round()
  
  high_conf_mask = s1_swf.gt(0)#//.or(s2_count.gt(1)) # water observed in both s1 and s2 in close temporal proximity
  return s2_water.max(s1_water).updateMask(high_conf_mask)



#%%

def get_swf(year=2020):

  # water swe/swf 12 bands of monthly prob + swf (s1,s2).
  builtChar = ee.Image("JRC/GHSL/P2023A/GHS_BUILT_C/2018").select('built_characteristics')
  urbanMask = ee.Image("JRC/GHSL/P2023A/GHS_BUILT_S_10m/2018").gt(0).reduce(ee.Reducer.anyNonZero()).Or(builtChar.gte(5)).Not()
  # Map.addLayer(urbanMask.not().selfMask(), {palette:'purple'}, 'urban mask', false)
  # building_height = builtChar.remap([11,12,13,14,15,21,22,23,24,25], [5,10,15,30,40,5,10,15,30,40])
  # Map.addLayer(building_height, {min:5, max:40, palette: ['#f1eef6','#d7b5d8','#df65b0','#dd1c77','#980043']}, 'building height', true)

  water = (ee.ImageCollection('projects/global-wetland-watch/assets/features/water')
              .filter(ee.Filter.eq('year', year))
              .mosaic()
              .updateMask(urbanMask)
            )

  monthly_swf = water.select("water.*").gt(70)
  monthly_sum = monthly_swf.reduce(ee.Reducer.sum())
  monthly_count = monthly_swf.reduce(ee.Reducer.count())
  monthly_swf = monthly_sum.divide(monthly_count).multiply(100).byte().rename('swf')

  # possible flood extent when swf > monthly averages
  maxWater = water.select("water.*").reduce(ee.Reducer.max()).gt(70)
  floodExtent = calc_episodic(water).updateMask(maxWater.Not()).rename('flood')

  # Map.addLayer(monthly_swf.selfMask(), {min:0, max:100, palette:blues}, 'monthly-swf', true)
  # Map.addLayer(water.select('s2_swf').selfMask(), {min:0, max:100, palette:blues}, 's2-swf', false)
  # // Map.addLayer(maxWater, {min:0, max:1}, ' maxWater', false)
  # Map.addLayer(floodExtent, {min:0, max:10, palette:rds}, 'episodic floods', true)

  return monthly_swf.unmask(), floodExtent.unmask()


# monthly_swf, floodExtent = get_swf(2020)


def get_full_swf():
  # https://code.earthengine.google.com/44f25d2c1a4dcbc2d198a8e7769546b1

  # Water collection
  water_col = ee.ImageCollection('projects/global-wetland-watch/assets/features/water').merge(
      ee.ImageCollection('projects/global-wetland-watch/assets/preview/water')
  )

  # Urban mask
  builtChar = ee.Image("JRC/GHSL/P2023A/GHS_BUILT_C/2018").select('built_characteristics')
  urbanMask = ee.Image("JRC/GHSL/P2023A/GHS_BUILT_S_10m/2018").gt(0).reduce(ee.Reducer.anyNonZero()).Or(
      builtChar.gte(5)
  ).Not()

  # Process water collection
  def process_water(image):
      binary = image.select("water.*").gt(70)
      sum_band = binary.reduce(ee.Reducer.sum()).rename('sum')
      count_band = binary.reduce(ee.Reducer.count()).rename('count')
      return sum_band.addBands(count_band)

  all_water = water_col.map(process_water)

  # Calculate final water surface frequency
  all_water_sum = all_water.select('sum').sum()
  all_water_count = all_water.select('count').sum()
  all_water_swf = all_water_sum.divide(all_water_count).multiply(100).byte()

  return all_water_swf.rename('swf')
