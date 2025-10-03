
#%%

# GEE export tiles: https://code.earthengine.google.com/6972bc6603b3415a03ed750403b98391

import ee

# Authenticate and initialize
ee.Authenticate()
ee.Initialize(opt_url='https://earthengine-highvolume.googleapis.com', project="global-wetland-watch")

from download.ccdc_V0 import stack_features


FEATURES = [
    # 'B2_INTP', 'B2_COS', 'B2_SIN', 'B2_COS2', 'B2_SIN2', 'B2_COS3',
    # 'B2_SIN3', 'B2_min', 'B6_INTP', 'B6_COS', 'B6_SIN', 'B6_COS2',
    # 'B6_SIN2', 'B6_COS3', 'B6_SIN3', 'B6_min', 'B11_INTP', 'B11_min',
    # 'VH_INTP', 'VH_COS', 'VH_SIN', 'VH_COS2', 'VH_SIN2', 'VH_COS3',
    # 'VH_SIN3', 'VH_min', 'HV_INTP'

    # # rfe_cor_N24
    # 'B11_min', 'B11_mean', 'B11_max', 'B6_max', 'B6_min', 'B5_apr', 'B2_min', 'B2_COS', 'B2_mean',
    # 'water_max', 'ndvi_jul', 'water_max_s1', 'ndvi_INTP', 'ndvi_amp', 'ndvi_mean', 'ndvi_max',
    # 'VH_max', 'VH_amp',  'VH_min', 'HV_apr', 'HH_amp', 'HV_max',  'HV_min', 'HH_max',
    # 'wetland_label_v2'

    # 'rfe_rmse_N30': 
    'B4_min', 'B4_mean', 'B6_min', 'B6_mean', 'B7_max', 'B7_mean',
    'B11_min', 'B11_mean', 'B11_oct', 'B11_apr', 'B12_min', 'B12_mean',
    'B12_oct', 'VH_mean', 'HV_min', 'HV_mean', 'HV_apr', 'HV_jul',
    'HH_max', 'HH_amp', 'ndvi_amp', 'ndvi_jul', 'ndvi_max', 'ndwi_jul',
    'ndwi_max', 'ndwi_mean', 'water_max', 'B12_rmse', 'water_rmse',
    'water_rmse_s1'
]


TOPO = ['twi', 'elevation', 'gww_hand_1000'] # 'gww_hand_100', 'gww_hand_1000', 'gww_hand_100K'
LABELS = ['wetland_label', 'world_cover']
FEATURES = FEATURES + TOPO + LABELS

"""Get a patch centered on the coordinates, as a numpy array."""
image = (stack_features(check_date="2022-07-01", version='v1')
            .select(FEATURES)
    ).reproject(crs="EPSG:4326", scale=10)


#%%


MajorTOM_100km_cell = ee.FeatureCollection("projects/global-wetland-watch/assets/grids/MajorTOM_cell_100km")
MajorTOM_10km_cell = ee.FeatureCollection("projects/global-wetland-watch/assets/grids/MajorTOM_cell_10km")


cell_name = '104U_822L'
cell = MajorTOM_10km_cell.filter(ee.Filter.eq("name", cell_name)).first()

# cell_name = '10U_83L'
# cell = MajorTOM_100km_cell.filter(ee.Filter.eq("name", cell_name)).first()



band_encoding = {
    "zlib": True,
    'complevel': 7,
    'fletcher32': True,
    "chunksizes": (1, 128, 128)
}

encoding = {band: band_encoding for band in FEATURES}

import xarray as xr

ds = xr.open_dataset(
    # ee.ImageCollection([image]),
    ee.ImageCollection('ECMWF/ERA5_LAND/HOURLY').filterDate('1992-10-05', '1992-11-01'),
    engine='ee',
    geometry=cell.geometry(),
    chunks={"x": 512, "y": 512},
    # crs="EPSG:4326",
    # scale=10 / 111320, # convert meters to degrees
    crs=cell.get("epsg").getInfo(),
    scale=20
)

ds

#%% 

# import torch 
# model = torch.jit.load("C:/gww-pytorch/outputs\saved_models\script_module.pt")

#%%
import time 

time_start = time.time()

# ds.to_netcdf(f"{cell_name}_enc.h5", engine="h5netcdf", encoding=encoding)
ds.to_zarr(f"outputs/zarr/{cell_name}_ECMWF.zarr", mode="w", compute=True)

time_end = time.time()
print(f"time used (minutes): {(time_end - time_start) / 60}")



#%%
if False:
    import xarray as xr

    # Read the Zarr dataset
    ds = xr.open_zarr("C:/gww-pytorch/outputs/zarr/104U_822L.zarr", chunks=512)
    ds