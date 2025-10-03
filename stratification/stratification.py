
#%%

""" Estimate how many points to sample for each type of wetlands per grid """

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt 
from shapely import wkt


def calculate_samples_per_cell(
        gdf_, 
        total_wetland_samples = 50000,
        total_nonwetland_samples = 50000
    ):

    wetland_classes = list(range(0, 31))       # 0-30 are wetlands
    non_wetland_classes = list(range(110, 171))  # 110-170 are non-wetlands

    # Compute total wetland and non-wetland pixel count per biome
    biome_stats = gdf_.groupby("BIOME_NUM").apply(lambda g: pd.Series({
        "wetland_pixels": g[g["wetland_type"].isin(wetland_classes)]["count"].sum(),
        "non_wetland_pixels": g[g["wetland_type"].isin(non_wetland_classes)]["count"].sum(),
    })).reset_index()

    biome_stats['total_pixels'] = biome_stats['wetland_pixels'] + biome_stats['non_wetland_pixels']
    biome_stats['biome_ratio'] = biome_stats['total_pixels'] / biome_stats['total_pixels'].sum()
    biome_stats['biome_ratio_wetland'] = biome_stats['wetland_pixels'] / biome_stats['wetland_pixels'].sum()
    biome_stats['biome_ratio_nonwetland'] = biome_stats['non_wetland_pixels'] / biome_stats['non_wetland_pixels'].sum()

    # Compute wetland ratio per biome
    biome_stats["wetland_ratio"] = biome_stats["wetland_pixels"] / (biome_stats["wetland_pixels"] + biome_stats["non_wetland_pixels"])

    # total_wetland_samples = 50000
    # total_nonwetland_samples = 50000
    # biome_stats['biome_samples'] = total_samples * biome_stats['biome_ratio']

    biome_stats['wetland_samples_per_biome'] = total_wetland_samples * biome_stats['biome_ratio_wetland']
    biome_stats['wetland_samples_per_biome'] = biome_stats['wetland_samples_per_biome'].apply(lambda x: 1000 if x < 1000 else x)

    biome_stats['non_wetland_samples_per_biome'] = total_nonwetland_samples * biome_stats['biome_ratio_nonwetland']
    biome_stats['non_wetland_samples_per_biome'] = biome_stats['non_wetland_samples_per_biome'].apply(lambda x: 1000 if x < 1000 else x)

    gdf_trail = gdf_.merge(biome_stats[["BIOME_NUM", "wetland_samples_per_biome", "non_wetland_samples_per_biome"]], on="BIOME_NUM")

    # Define a function to calculate samples per cell
    def calculate_samples_per_cell_for_each_biome(df, wetland_flag):
        type_ratio = df["count"] / (1 + df["count"].sum())

        if wetland_flag == 1:
            samples_per_cell  = (type_ratio * gdf_trail["wetland_samples_per_biome"]).round()
        else:
            samples_per_cell = (type_ratio * gdf_trail["non_wetland_samples_per_biome"]).round()
        
        return samples_per_cell

    # Iterate through unique 'BIOME_NUM' and 'wetland_flag' values
    for biome, wetland_flag in [(biome, wetland_flag) for biome in gdf_trail['BIOME_NUM'].unique() for wetland_flag in [1, 0]]:
        
        # Filter dataframe by biome and wetland_flag
        df = gdf_trail[(gdf_trail['BIOME_NUM'] == biome) & (gdf_trail['wetland_flag'] == wetland_flag)]
        
        # Apply the function to calculate samples per cell
        gdf_trail.loc[df.index, 'samples_per_cell'] = calculate_samples_per_cell_for_each_biome(df, wetland_flag)


    return gdf_trail


#%%

wetland_cols = [f'type_{i}' for i in range(0, 31)]
nonwetland_cols = [f'type_{i}' for i in range(110, 170, 10)]
type_names = wetland_cols + nonwetland_cols


df = pd.read_csv("outputs/outputs_grids/Colombia_grid_20km_strata_V1.csv")
df.loc[df['BIOME_NUM']==-1, 'BIOME_NUM'] = 14 

df['geometry'] = df['geometry'].apply(wkt.loads) # convert wkt into shapely polygon
gdf = gpd.GeoDataFrame(df, geometry='geometry', crs='EPSG:4326')

gdf['density_class'] = pd.cut(gdf['wetland_ratio'], bins=[-1, 10, 50, 200], labels=[1, 2, 3])
gdf['biome_density'] = 'B' + gdf['BIOME_NUM'].astype(int).astype(str) + '_D' + gdf['density_class'].astype(str)


# convert type 0-30 into a single column
df_melt = gdf.melt(
    id_vars=['cell_name', 'BIOME_NUM', 'density_class', 'geometry'],
    value_vars=type_names,
    var_name='wetland_type',
    value_name='count'
)

df_melt['wetland_type'] = df_melt['wetland_type'].str.extract(r'(\d+)').astype(int)
df_melt['wetland_flag'] = df_melt['wetland_type'].apply(lambda x: x < 100).astype(int)
df_melt = df_melt.sort_values(by=['cell_name', 'density_class', 'wetland_type'], ascending=[False, False, True])
df_melt = df_melt[['cell_name', 'BIOME_NUM', 'density_class', 'wetland_flag', 'wetland_type', 'count', 'geometry']]
df_melt


samples_per_cell = calculate_samples_per_cell(df_melt, total_wetland_samples=5000, total_nonwetland_samples=5000)
samples_per_cell


#%%

""" sample points based on the total number of points to sample per grid """

import numpy as np
from shapely.geometry import Point

# Function to generate random points within a polygon
def random_points_in_polygon(polygon, num_points):
    minx, miny, maxx, maxy = polygon.bounds
    points = []
    while len(points) < num_points:
        random_point = Point(np.random.uniform(minx, maxx), np.random.uniform(miny, maxy))
        if polygon.contains(random_point):
            points.append(random_point)
    return points


gdf_grid = samples_per_cell[['cell_name', 'samples_per_cell']].groupby('cell_name').sum()
gdf_grid = pd.merge(gdf[["cell_name", 'BIOME_NUM', 'density_class', "geometry"]], gdf_grid, on='cell_name', how='left')

# Generate sample points
gdf_grid["wetland_sample_points"] = gdf_grid.apply(
    lambda row: random_points_in_polygon(row.geometry, int(row["samples_per_cell"])) if row["samples_per_cell"] > 0 else [], axis=1
)


# Convert sampled points into a separate GeoDataFrame
sampled_points = []
for _, row in gdf_grid.iterrows():
    for pt in row["wetland_sample_points"]:
        sampled_points.append({"geometry": pt, "biome": row["BIOME_NUM"], "grid": row["cell_name"]})


sampled_gdf = gpd.GeoDataFrame(sampled_points, geometry="geometry", crs=gdf_grid.crs)
sampled_gdf


#%%
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("white_green_darkgreen", ["white", "green", "darkgreen"])

fig, ax = plt.subplots(figsize=(60, 30))
gdf.plot(ax=ax, column='BIOME_NUM', cmap='viridis', alpha=1)
gdf.plot(ax=ax, column='density_class', cmap=cmap, alpha=0.5, vmin=0, vmax=3)
gdf.plot(ax=ax, facecolor="none", alpha=0.2)
sampled_gdf.plot(ax=ax, facecolor="black", markersize=0.2, color="blue", alpha=0.5)

# fig.savefig("stratification_100K.pdf")