import ee
ee.Initialize(project="dhi-wetlands-403206")

from download.ccdc import get_fused_label, topo_features
fused_label = get_fused_label(country='Italy')

def get_features(country_name='colombia', feature_name='ccdc', aoi=None, label_band='fused_label'):
    
    if "ccdc" == feature_name:
        from download.ccdc import stack_features
        image = stack_features(check_date="2022-07-01")
        image = image.float()
                 
        if 'colombia' == country_name.lower():
            bandList = [
                # 'rfe_rmse_N30' # ccdc
                'B4_min', 'B4_mean', 'B6_min', 'B6_mean', 'B7_max', 'B7_mean',
                'B11_min', 'B11_mean', 'B11_oct', 'B11_apr', 'B12_min', 'B12_mean', 'B12_oct', 
                'VH_mean', 'HV_min', 'HV_mean', 'HV_apr', 'HV_jul', 'HH_max', 'HH_amp', 
                'ndvi_amp', 'ndvi_jul', 'ndvi_max', 'ndwi_jul',
                'ndwi_max', 'ndwi_mean', 'water_max', 
                'B12_rmse', 'water_rmse', 'water_rmse_s1',
                'twi', 'elevation', 'gww_hand_1000'
            ]
        
        else:
            bandList = [
                # 'rfe_rmse_N30': if PALSAR is not available
                'B4_min', 'B4_mean', 'B6_min', 'B6_mean', 'B7_max', 'B7_mean',
                'B11_min', 'B11_mean', 'B11_oct', 'B11_apr', 'B12_min', 'B12_mean', 'B12_oct', 
                'VH_INTP', 'VH_jul', 'VH_max', 'VH_mean', 'VH_amp', 'VV_mean', 'VV_min', # Sentinel-1 RFE, VH_INTP
                'ndvi_amp', 'ndvi_jul', 'ndvi_max', 'ndwi_jul',
                'ndwi_max', 'ndwi_mean', 'water_max', 
                'B12_rmse', 'water_rmse', 'water_rmse_s1',
                'twi', 'elevation', 'gww_hand_1000'
            ]


    if 'efm' == feature_name:
        # FEATURES = [f"A{str(i).zfill(2)}" for i in range(0, 64)]
        bandList = [
                'A01', 'A03', 'A04', 'A05', 'A06', 'A09', 'A17', 'A27', 'A30', 'A36', 
                'A37', 'A39', 'A40', 'A44', 'A45', 'A50', 'A51', 'A52', 'A56', 'A61',
            ]
        
        # EFM features
        image = (ee.ImageCollection('projects/mldp-partners/assets/preview/efm_v2_preview')
                    .filterDate("2022-01-01", "2023-01-01")
                    .filterBounds(aoi)
                    .mosaic()
                ).float() # .multiply(1e4).int16()
        
    if 'stat' == feature_name:
        from download.stat_features import statistical_features
        
        topo = topo_features()
        image = statistical_features(aoi)
        
        bandList = image.bandNames().getInfo()
        print(bandList)
        
        # bandList = [
        #         'B2_min', 'B3_min', 'B4_min', 'B8_min', 'B11_min', 'B12_min', 
        #         'NDVI_min', 'NDVI_max', 'NDWI_min', 'NDWI_max', 'NDVI_stdDev', 'NDWI_stdDev', 
        #         'VH_min', 'VH_max', 'VV_min', 'VV_max', 'VH_stdDev', 'VV_stdDev',
        #         'elevation'
        #     ]

        # image = image.addBands(topo.select(['elevation'])).int16()
        
    if label_band is not None:
        label = get_fused_label(country=country_name)
        
        # Be very careful here since this will map non-wetland to 0 by default, causing the confusion bewtween non-wetlands and sandy shoreline.
        label = label.unmask() # 1-34 for wetlands (27 for Ocean), 110-170 for non-wetlands, 180 was remapped into 27, 35 denotes other unclassified, 0 for masked pixels.
        bandList.append('fused_label')
        return image.addBands(label).select(bandList), bandList
    
    else:
        return image.select(bandList), bandList
  



if __name__ == "__main__":
    
    aoi_colombia = ee.FeatureCollection("projects/global-wetland-watch/assets/eo4wi/aoi_Colombia")  
    roi = aoi_colombia.union()
    query_roi = roi.geometry().buffer(-5000).bounds()
    
    image, bandList = get_features(
                        country_name='italy', 
                        feature_name='ccdc', 
                        aoi=None, 
                        label_band='fused_label')

    print(len(bandList))
    print(bandList)
    
    print("----------------------------- \n")
    bandNames = image.bandNames().getInfo()
    print(len(bandNames))
    print(bandNames)
    
    assert len(bandNames) == len(bandList)
    