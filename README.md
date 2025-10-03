# gww-pytorch



## Point Stratification
This section was used to allocate points for each types of wetlands based on the following 3 principles:
- proportional sampling across biome, which ensures the diversity of wetland types across different biomes is represented
- balanced sampling over wetland and non-wetland classes in each biome types, which helps the model learn to distinguish between wetland and non-wetland areas effectively
- point allocation based on the class ratio in each biome, which reflects the actual distribution of wetland and non-wetland areas within each biome.

Generate 20km and 5km MajorTOM grids, 20km grids for stratification while 5km for downloading inference tile.
``` bash
python -m download.major_tom_grid
```

Wetland Statistics Based on 20km Grids
``` bash
python -m stratification.step1_grid_based_statistic
```

Point allocation based on grid-level wetland statistics 
``` python
stratification/step2_stratification_by_grids_20km.ipynb
```

Sample allocated points to path (e.g., data/italy/*_points.csv)
``` bash
python -m stratification.step3_stratified_sampling
```

## Dataset Preparation

Download train and test patches by specifying country_name (Italy, Colombia, etc.) and feature_name (ccdc, efm, and stat)
``` python
python -m download.export_train_patches_to_tiff -country_name=Italy -feature_name=stat -label_band=fused_label -scale=10 -patch_size=256 -v
```

remember to change the save directory in download/export_train_patches_to_tiff.py
``` python 
root_dir = Path("/home/p/u/puzhao/gww_datastore/inputs")
```

Once train patches were downloaded, you can calculate the mean and standard devation (STD) of train set for data normalization. 
``` python 
python download/mean_std_tiff.py
```

And the class distribution could also be analyzed via the following script, and label mapping dict can be generated too (you may need some manual work to determine the final label mapping).
``` python 
python data/italy/tile_class_distribution.py
python data/italy/tile_class_distribution.ipynb
```

Having MEAN_STD_DICT, class distribution, and label mapping dict ready, you can then update the config file: config/italy_ccdc.yaml.
``` yaml
MEAN_STD_DICT:
    B4_min:
        mean: 0.11335175907576334
        std: 0.3495009995473124
...

label_mapping:
  0: 1
  1: 2
  2: 3
  3: 4
  5: 5
...

reverse_mapping:
  0: 255
  1: 0
  2: 1
  3: 2
  4: 3
  5: 5
...
```




## Model Training
All config files are in the folder: config/italy_ccdc.yaml
``` bash 
python train.py --config-name=italy_ccdc.yaml \
            debug=False \
            Dataset.use_topo=True \
            Dataset.patch_size=256 \
            Model.arch=Unet \
            Model.encoder=efficientnet-b0 \
            Model.loss_type=dice_focal \
            Model.lambda_dice=0.5 \
            Model.non_wetland_weight=0.05 \
            Train.weight_decay=0.01 \
            Train.batch_size=32 \
            Train.max_epochs=20 \
            RUN.run_note=baseline
```


## Model Inference
### download 5km inference tiles

``` bash
python -m download.export_inference_data_by_cell -country_name=Italy -feature_name=stat -max_cpus=32 -v
```

### model inference 

how to run inference 
``` bash 
python -m inferer.vrt_inference_slide_win
```

run inference on a single geotiff file
``` python
infer = Infer(
            country_name=country_name, 
            feature_name=feature_name, 
            use_artifact=True, 
            artifact_name=artifact_dict[feature_name],
            run_name=None,
            patch_size=256, 
            overlap=32
        )

# run inference on a single geotiff file
infer.infer_on_geotiff(url="/home/p/u/puzhao/gww_datastore/inputs/italy/stat_aoi1.tif")
```

Run inference over all 20km grid intersects the country boundary, based on created *.vrt file. Please change in the inferer/vrt_inference_slide_win.py
In this mode, 20km grid polygon was used to query 5km tile geotiff and a vrt file would be created without explictly writing into a mosaic geotiff.
``` python
infer = Infer(
            country_name=country_name, 
            feature_name=feature_name, 
            use_artifact=True, 
            artifact_name=artifact_dict[feature_name],
            run_name=None,
            patch_size=256, 
            overlap=32
        )

# Run inference over all 20km grid intersects the country boundary, based on created *.vrt file.
infer.vrt_inference()
```

### upload predicted results into GEE

You may need to set up the path to the predicted results, and correspoding properties you would like to have in GEE.
``` python
python upload.py
```

### Congrats, you've finished the pipeline!



