
#%%
import os
import numpy as np
from pathlib import Path

import rasterio
import h5py

PATCH_SIZE = 256

from download.feature_bank import get_features

country_name='italy'
feature_name='stat'

_, FEATURES = get_features(country_name=country_name, feature_name=feature_name, aoi=None, label_band=None)


import os
import numpy as np
import rasterio
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from pathlib import Path


def clip_center_patch(value):
    size = value.shape[1]
    start = (size - PATCH_SIZE) // 2
    end = start + PATCH_SIZE
    value = value[start:end, start:end]
    
    return value

def process_file(filename, data_dir, FEATURES):
    stats = {band: {"sum": 0.0, "squared_sum": 0.0, "count": 0} for band in FEATURES}
    try:
        with rasterio.open(data_dir / filename) as src:
            band_names = src.descriptions
            for band in FEATURES:
                try:
                    band_index = band_names.index(band) + 1  # +1 because bands are 1-based
                    value = src.read(band_index)
                    # value = clip_center_patch(value)
                    
                    # Handle inf and nan values
                    value = np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
                    
                    stats[band]["sum"] += np.sum(value)
                    stats[band]["squared_sum"] += np.sum(np.square(value))
                    stats[band]["count"] += np.size(value)
                    
                except ValueError:
                    print(f"Band {band} not found in file {filename}")
        
        return stats
    
    except Exception as e:
        print(f"{filename}: {e}")

def compute_mean_and_std(data_dir, FEATURES):
    data_dir = Path(data_dir)
    fileList = os.listdir(data_dir)
    print(f"num of files: {len(fileList)}")
    
    # Use multiprocessing to process files in parallel
    with Pool(cpu_count()) as pool:
        results = list(tqdm(pool.starmap(process_file, [(filename, data_dir, FEATURES) for filename in fileList]), total=len(fileList)))
    
    # Aggregate results from all files
    aggregated_stats = {band: {"sum": 0.0, "squared_sum": 0.0, "count": 0} for band in FEATURES}
    for result in results:
        for band in FEATURES:
            aggregated_stats[band]["sum"] += result[band]["sum"]
            aggregated_stats[band]["squared_sum"] += result[band]["squared_sum"]
            aggregated_stats[band]["count"] += result[band]["count"]
    
    # Compute mean and std for each feature
    final_results = {}
    for band in FEATURES:
        total_sum = aggregated_stats[band]["sum"]
        total_squared_sum = aggregated_stats[band]["squared_sum"]
        total_count = aggregated_stats[band]["count"]

        mean = total_sum / total_count
        variance = (total_squared_sum / total_count) - np.square(mean)
        std = np.sqrt(variance)
        
        final_results[band] = {"mean": mean, "std": std}
    
    return final_results




# h5f = h5py.File("C:\DHI\gww-pytorch\outputs/rfe_rmse_N30/rfe_rmse_N30_train_first_10.h5")
data_dir = Path(f"/home/p/u/puzhao/gww_datastore/inputs/{country_name}/{feature_name}_tiles_256_train")

# Compute mean and std
mean_std_results = compute_mean_and_std(data_dir, FEATURES)

# # Print results
# for feature, stats in mean_std_results.items():
#     print(f"Feature: {feature}, Mean: {stats['mean']:.4f}, Std: {stats['std']:.4f}")


""" to JSON """
import json
json_url = f"data/{country_name}/{feature_name}_mean_std_{PATCH_SIZE}.json"
with open(json_url, "w") as f:
    json.dump(mean_std_results, f, indent=4)
    

with open(json_url, 'r') as file:
    MEAN_STD_DICT = json.load(file)

import yaml
yaml_data = yaml.dump(MEAN_STD_DICT, default_flow_style=False, sort_keys=False)
with open(f"data/{country_name}/{feature_name}_mean_std_{PATCH_SIZE}.yaml", 'w') as file:
    file.write(yaml_data)


# #%%
# 2K 
# mean_std_results = {
#  'B4_min': {'mean': 0.10860299345979547, 'std': 0.08890209334881298},
#  'B4_mean': {'mean': 0.13641279276044488, 'std': 0.10182205569732655},
#  'B6_min': {'mean': 0.34771982665505985, 'std': 0.1863980234214177},
#  'B6_mean': {'mean': 0.4052074855288305, 'std': 0.18687962568634142},
#  'B7_max': {'mean': 0.5475979127804825, 'std': 0.2573572806401475},
#  'B7_mean': {'mean': 0.4755929133654419, 'std': 0.2256465305603502},
#  'B11_min': {'mean': 0.3180158808470957, 'std': 0.19072012644344236},
#  'B11_mean': {'mean': 0.37928220388256334, 'std': 0.20762681566071417},
#  'B11_oct': {'mean': 0.3607884849406863, 'std': 0.21111677897029762},
#  'B11_apr': {'mean': 0.43234607513817713, 'std': 0.24208652271075606},
#  'B12_min': {'mean': 0.18055034578539, 'std': 0.13673922108480097},
#  'B12_mean': {'mean': 0.22825833640425677, 'std': 0.1575669675457919},
#  'B12_oct': {'mean': 0.20867393974516235, 'std': 0.15708018866337908},
#  'VH_mean': {'mean': -17.48419919248704, 'std': 5.38604859374754},
#  'HV_min': {'mean': -18.913389263557985, 'std': 5.593930351259041},
#  'HV_mean': {'mean': -18.359021120380667, 'std': 5.248755917094778},
#  'HV_apr': {'mean': -18.463072480773704, 'std': 5.291319715770718},
#  'HV_jul': {'mean': -18.376017840280774, 'std': 5.284697907368386},
#  'HH_max': {'mean': -10.90259525209973, 'std': 4.318119204057148},
#  'HH_amp': {'mean': 1.2472652899298542, 'std': 1.5464232874462431},
#  'ndvi_amp': {'mean': 0.08293231493497395, 'std': 0.17472001796155281},
#  'ndvi_jul': {'mean': 0.23727854787879674, 'std': 0.23436895876175964},
#  'ndvi_max': {'mean': 0.26762497907184996, 'std': 0.19721176764498563},
#  'ndwi_jul': {'mean': -0.20986022951195552, 'std': 0.21611514760852918},
#  'ndwi_max': {'mean': -0.1749196819798346, 'std': 0.21145720153443956},
#  'ndwi_mean': {'mean': -0.20589564728089718, 'std': 0.18042404411801538},
#  'water_max': {'mean': 0.15083235864587358, 'std': 0.3680440300640732},
#  'B12_rmse': {'mean': 0.037147229679721096, 'std': 0.02542045095641636},
#  'water_rmse': {'mean': 0.029784101435825765, 'std': 0.06124875166223314},
#  'water_rmse_s1': {'mean': 1.0129993375918962, 'std': 0.7269987225493817},
#  'twi': {'mean': 5.251048676187838, 'std': 3.5773830806382083},
#  'elevation': {'mean': 507.89599676523864, 'std': 1010.0307090775373},
#  'gww_hand_1000': {'mean': 29.403920034220036, 'std': 102.3441671735126}
#  }