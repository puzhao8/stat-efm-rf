import ee
import xarray as xr
import numpy as np
from google.auth import compute_engine
from google.auth.transport.requests import AuthorizedSession

from retry import retry
import requests
from zipfile import ZipFile
from io import BytesIO
import rioxarray

# Initialize GEE
ee.Initialize()

# Load your FeatureCollection containing all regions
FAO = ee.FeatureCollection("FAO/GAUL_SIMPLIFIED_500m/2015/level0")
global_cells = ee.FeatureCollection("projects/global-wetland-watch/assets/grids/MajorTOM_grid_5km")

aoi = ee.Geometry.Rectangle([-75.00454536113558,9.02503714897683, -74.32888618144808,9.707943629791037])
country = FAO.filter(ee.Filter.inList("ADM0_NAME", ["Colombia"]))
grids = global_cells.filterBounds(aoi)


import ee
import requests
import xarray as xr
import rioxarray as rio
from dask.distributed import Client
import os

# Initialize GEE
ee.Initialize()


# Define the image to download (e.g., Sentinel-2)
image = ee.Image('COPERNICUS/S2_HARMONIZED/20151022T152922_20160412T135825_T18PWR')  # Replace with your image ID

# Define the scale and coordinate reference system (CRS)
scale = 10  # Resolution in meters
crs = 'EPSG:4326'  # Coordinate reference system (e.g., WGS84)

# Divide the ROI into smaller chunks
chunk_size = 5000  # Size of each chunk in meters (adjust to stay under 32 MB)



# Function to download a chunk
@retry(tries=10, delay=1, backoff=2)
def download_chunk(feature):
    region = ee.Geometry(feature['geometry'])
    url = image.getDownloadURL({
        'scale': scale,
        'crs': crs,
        'region': region,
        'format': 'GEO_TIFF'
    })
    response = requests.get(url)
    chunk_filename = f'chunk_{feature["id"]}.tif'
    with open(chunk_filename, 'wb') as f:
        f.write(response.content)
    return chunk_filename

# Function to fetch grid tiles in batches
def fetch_grid_tiles(grid, batch_size=1000):
    grid_list = grid.toList(grid.size())
    num_tiles = grid_list.size().getInfo()
    tiles = []
    for i in range(0, num_tiles, batch_size):
        batch = grid_list.slice(i, i + batch_size).getInfo()
        tiles.extend(batch)
    return tiles



if __name__ == "__main__":
    
    # Initialize Dask client for parallel processing
    client = Client()  # Start a Dask client (local or distributed)

    # Fetch grid tiles in batches
    grid_tiles = fetch_grid_tiles(grids, batch_size=1000)

    # Use Dask to parallelize the download of chunks
    chunk_filenames = []
    for feature in grid_tiles:
        # Submit each chunk download as a Dask task
        future = client.submit(download_chunk, feature)
        chunk_filenames.append(future)

    # Wait for all downloads to complete
    chunk_filenames = client.gather(chunk_filenames)

    # Load each chunk into an xarray Dataset using rioxarray
    chunks = []
    for filename in chunk_filenames:
        chunk = rio.open_rasterio(filename)
        chunks.append(chunk)

    # Combine chunks into a single xarray dataset
    combined_ds = xr.combine_by_coords(chunks)

    # Save to Zarr
    combined_ds.to_zarr('outputs/gee_to_zarr.zarr', mode='w')

    # Clean up temporary chunk files
    for filename in chunk_filenames:
        os.remove(filename)
