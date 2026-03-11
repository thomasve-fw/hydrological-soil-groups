import geopandas as gpd
import geemap
import ee
import numpy as np
import os
import matplotlib.pyplot as plt
import rasterio
from rasterio.mask import mask
from rasterio.warp import calculate_default_transform, reproject, Resampling
import requests
from pathlib import Path
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

def download_openlandmap_layers(data_dir):
    """
    Download OpenLandMap soil layers (silt, clay, pH) from OpenGeohub at multiple soil depths.
    """
    download_links = [
        "https://s3.opengeohub.org/global-soil/global_soil_props_v20250523/silt.tot_iso.11277.2020.wpct_m_30m_b30cm..60cm_20200101_20221231_g_epsg.4326_v20250523.tif",
        "https://s3.opengeohub.org/global-soil/global_soil_props_v20250523/silt.tot_iso.11277.2020.wpct_m_30m_b60cm..100cm_20200101_20221231_g_epsg.4326_v20250523.tif",
        "https://s3.opengeohub.org/global-soil/global_soil_props_v20250523/silt.tot_iso.11277.2020.wpct_m_120m_b0cm..30cm_20200101_20221231_g_epsg.4326_v20250523.tif",
        "https://s3.opengeohub.org/global-soil/global_soil_props_v20250523/clay.tot_iso.11277.2020.wpct_m_30m_b0cm..30cm_20200101_20221231_g_epsg.4326_v20250523.tif",
        "https://s3.opengeohub.org/global-soil/global_soil_props_v20250523/clay.tot_iso.11277.2020.wpct_m_30m_b30cm..60cm_20200101_20221231_g_epsg.4326_v20250523.tif",
        "https://s3.opengeohub.org/global-soil/global_soil_props_v20250523/clay.tot_iso.11277.2020.wpct_m_30m_b60cm..100cm_20200101_20221231_g_epsg.4326_v20250523.tif",
        "https://s3.opengeohub.org/global-soil/global_soil_props_v20250204_mosaics/ph.h2o_iso.10390.2021.index_m_30m_b0cm..30cm_20200101_20221231_g_epsg.4326_v20250204.tif",
        "https://s3.opengeohub.org/global-soil/global_soil_props_v20250204_mosaics/ph.h2o_iso.10390.2021.index_m_30m_b30cm..60cm_20200101_20221231_g_epsg.4326_v20250204.tif",
        "https://s3.opengeohub.org/global-soil/global_soil_props_v20250204_mosaics/ph.h2o_iso.10390.2021.index_m_30m_b60cm..100cm_20200101_20221231_g_epsg.4326_v20250204.tif"
    ]
    folder_path = data_dir / "OpenLandMap_soildb"

    for link in download_links[:3]:
        # Extract filename components from URL
        filename_original = link.split("/")[-1]
        variable_name = filename_original.split(".")[0]  # e.g., 'silt.tot_iso'
        soil_depth = filename_original.split("_")[4][1:]  # Extract depth range from filename

        filename_new = f"{variable_name}_{soil_depth}.tif"
        filepath = folder_path / filename_new

        print(filename_new)

        # Download file with progress bar
        try:
            print(f"Downloading {filename_new}...")
            response = requests.get(link, stream=True)
            response.raise_for_status()

            # Get total file size for progress tracking
            total_size = int(response.headers.get('content-length', 0))
            
            # Write file in chunks with progress bar
            with open(filepath, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, desc=filename_new) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))
            
            print(f"✓ Saved to {filepath}")

        except requests.exceptions.RequestException as e:
            print(f"✗ Failed to download {filename_new}: {e}")


def resample_first_layer(filepath, new_data_dir, aoi_gdf, aoi_name):
    """
    Resample reference layer to match desired resolution and AOI extent.
    Creates a standard grid that other layers will be resampled to.
    """
    print(f"Resampling reference layer to preset resolution and extent.")
    # Target resolution: 1/1200 degrees ≈ 30m at the equator
    TARGET_RESOLUTION = 1/1200 

    # Set target resolution and extent
    with rasterio.open(filepath) as src:        
        # Reproject AOI to match raster CRS
        aoi_gdf = aoi_gdf.to_crs(src.crs)
        mask_bounds_aoi = aoi_gdf.total_bounds
        minx, miny, maxx, maxy = mask_bounds_aoi  # AOI bounds in raster CRS

        # Calculate grid dimensions based on target resolution
        target_height = int(np.ceil((maxy - miny) / TARGET_RESOLUTION))
        target_width = int(np.ceil((maxx - minx) / TARGET_RESOLUTION))
        
        # Initialize array with nodata values
        nodata_value = -9999
        resampled_data = np.full((src.count, target_height, target_width),
                                 nodata_value, 
                                 dtype=np.float32)

        # Define transform for new grid
        resampled_transform = rasterio.transform.from_bounds(minx, miny, maxx, maxy,
                                                             width=target_width, 
                                                             height=target_height)

        # Reproject and resample all bands to new grid
        dst_crs = "EPSG:4326"  # Ensure output is in WGS84
        reproject(
            source=rasterio.band(src, list(range(1, src.count + 1))),
            destination=resampled_data,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_nodata=nodata_value,
            dst_transform=resampled_transform,
            dst_crs=dst_crs,  # Ensure output is in WGS84
            dst_dtype=np.float32,
            resampling=Resampling.nearest
        )
        
        # Update output profile with new dimensions and transform
        out_profile = src.profile.copy()
        out_profile.update({
            'height': target_height,
            'width': target_width,
            'transform': resampled_transform,
            'nodata': nodata_value,
            'dtype': np.float32,
            'crs': dst_crs
        })
        
    # Write to file
    output_folder = new_data_dir / "reference_layer"
    os.makedirs(output_folder, exist_ok=True)
    output_filepath = output_folder / f"{filepath.stem}_{aoi_name}_resampled.tif"

    with rasterio.open(output_filepath, 'w', **out_profile) as dst:
        dst.write(resampled_data)

    print(f"✓ Resampled reference layer saved to {output_filepath.stem}")
    return output_filepath, out_profile

def resample_other_layers(layer_filepath, variable_name, new_data_dir, ref_filepath, aoi_gdf, aoi_name):
    """
    Resample layers to match the resolution, extent, and grid of the reference layer.
    Fills missing data using nearest-neighbor interpolation.
    """
    # Read reference layer properties to use as target for resampling
    with rasterio.open(ref_filepath) as src:
        ref_data = src.read()
        ref_transform = src.transform
        ref_profile = src.profile
        ref_crs = src.crs
        ref_nodata = src.nodata if src.nodata is not None else -9999
        ref_width = src.width
        ref_height = src.height
        ref_dtype = src.dtypes[0]
        
    with rasterio.open(layer_filepath) as src:
        # Initialize array with reference nodata value
        resampled_data = np.full((src.count, ref_height, ref_width),
                                ref_nodata, 
                                dtype=ref_dtype)

        # Reproject and resample all bands to reference grid
        reproject(
            source=rasterio.band(src, list(range(1, src.count + 1))),
            destination=resampled_data,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_nodata=ref_nodata,
            dst_transform=ref_transform,
            dst_crs=ref_crs,
            resampling=Resampling.bilinear  # You can choose another resampling method
        )

        # Update profile with reference layer properties
        out_profile = src.profile.copy()
        out_profile.update({
            'height': ref_height,
            'width': ref_width,
            'transform': ref_transform,
            'nodata': ref_nodata,
            'dtype': ref_dtype,
            'interleave': 'band'
        })

        # Apply reference layer mask (ensure nodata cells match)
        masked_data = np.where(ref_data != ref_nodata, resampled_data, ref_nodata)
        
        # Extract first band and convert to 2D array
        converted_data = masked_data[0]

        # Identify valid and missing data cells
        valid_mask = (converted_data != ref_nodata)
        fill_mask = (~valid_mask) & (ref_data[0] != ref_nodata)  # Missing data in valid areas

        # Fill missing data using nearest-neighbor interpolation
        distance, indices = distance_transform_edt(~valid_mask, return_indices=True)
        filled_data = converted_data.copy()
        filled_data[fill_mask] = converted_data[indices[0][fill_mask], indices[1][fill_mask]]

        # Write resampled data to file
        output_folder = Path(new_data_dir) / variable_name
        output_folder.mkdir(parents=True, exist_ok=True)
        output_file = output_folder / f"{layer_filepath.stem}_{aoi_name}_resampled.tif"

        
        with rasterio.open(output_file, 'w', **out_profile) as dst:
            dst.write(resampled_data)

def reduce_soil_depths_cec(layer_filepaths, variable_name, new_data_dir):
    """
    Aggregate CEC layer from finer depth intervals to match standard depth ranges.
    Combines 0-5, 5-15, 15-30 cm layers into 0-30 cm layer using weighted averaging.
    """

    # Define original depth intervals and target depth ranges
    original_depths = {
        "0-5": [0, 5], "5-15": [5, 15], "15-30": [15, 30],
        "30-60": [30, 60], "60-100": [60, 100]
    }
    target_depths = {"0..30": [0, 30], "30..60": [30, 60], "60..100": [60, 100]}
    
    for depth_name, target_range in target_depths.items():
        # Find original depth intervals that fall within target range
        corresponding_depths = [
            d for d in original_depths.values() 
            if d[0] >= target_range[0] and d[1] <= target_range[1]
        ]

        # Skip if target range has fewer than 2 sub-intervals to aggregate
        if len(corresponding_depths) <= 1:
            print(f"Skipping {depth_name}: fewer than 2 original depths found.")
            continue

        # Find file paths matching the original depth intervals
        original_layer_paths = []
        for fp in layer_filepaths:
            for depth_interval in corresponding_depths:
                depth_str = f"{depth_interval[0]}cm..{depth_interval[1]}cm"
                if depth_str in fp.stem and variable_name in fp.stem:
                    original_layer_paths.append(fp)
        
        # Read all original layers
        data_arrays = []
        for layer_fp in original_layer_paths:
            with rasterio.open(layer_fp) as src:
                data = src.read(1)  # Read first band
                data_arrays.append(data)
                ref_profile = src.profile  # Save profile for output

        # Compute weighted average (weight by depth interval thickness)
        layer_weights = [d[1] - d[0] for d in corresponding_depths]
        averaged_data = np.average(data_arrays, axis=0, weights=layer_weights)
        
        # Create output profile with averaged data dtype
        out_profile = ref_profile.copy()
        out_profile.update({'dtype': averaged_data.dtype})
        
        # Write aggregated data to new file
        output_folder = layer_fp.parent
        output_folder.mkdir(parents=True, exist_ok=True)
        output_file = output_folder / f"{variable_name}_{depth_name}.tif"
        
        with rasterio.open(output_file, 'w', **out_profile) as dst:
            dst.write(averaged_data, 1)

        return output_file

def download_gee_layer(variable_name, aoi_gdf, aoi_name, new_data_dir):
    """
    Download and clip GEE WTD steady-state layer to AOI extent.
    """
    # Initialize Earth Engine (requires authentication on first run)
    CLOUD_PROJECT_ID = "sosia-468813" # Replace with your GCP project ID
    try:
        ee.Initialize(project=CLOUD_PROJECT_ID)
    except ee.EEException:
        ee.Authenticate(force=True)
        ee.Initialize(project=CLOUD_PROJECT_ID)
    
    # Load the steady-state WTD image from GEE
    wtd_ss = ee.Image("projects/sat-io/open-datasets/GLOBGM/STEADY-STATE/globgm-wtd-ss")
    
    # Convert AOI GeoDataFrame to ee.FeatureCollection, then extract geometry
    aoi_fc = geemap.geopandas_to_ee(aoi_gdf)
    aoi_geom = aoi_fc.geometry()
    
    # Clip WTD layer to AOI
    wtd_clipped = wtd_ss.clip(aoi_geom)
    
    # Set output path
    output_folder = Path(new_data_dir) / variable_name
    output_folder.mkdir(parents=True, exist_ok=True)
    output_filepath = output_folder / f"wtd_{aoi_name}.tif"
    
    # Download file directly to your computer
    print(f"Downloading WTD layer to {output_filepath}...")
    geemap.ee_export_image(
        ee_object=wtd_clipped,
        filename=str(output_filepath),
        scale=90,
        region=aoi_geom,
        file_per_band=False
    )
    
    print(f"✓ Downloaded {variable_name} layer to {output_filepath}")
    return output_filepath


def clip_to_aoi(filepath, aoi_gdf, aoi_name, new_data_dir, variable_name):
    """
    Clip raster to area of interest (AOI) bounds and save to New_Data folder.
    """
    print(f"Clipping {variable_name} to AOI...")
    
    # Clip raster to AOI geometry and extract bounds
    with rasterio.open(filepath) as src:
        clipped_image, clipped_transform = mask(src, aoi_gdf.geometry, crop=True)
        clipped_meta = src.meta.copy()
        clipped_meta.update({
            'height': clipped_image.shape[1],
            'width': clipped_image.shape[2],
            'transform': clipped_transform
        })

    # Standardize nodata value to -9999
    clipped_image[clipped_image == src.nodata] = -9999
    clipped_meta['nodata'] = -9999
    
    # Create output directory and file path
    output_folder = Path(new_data_dir) / variable_name
    output_folder.mkdir(parents=True, exist_ok=True)
    output_filepath = output_folder / f"{filepath.stem}_{aoi_name}_clipped.tif"

    # Write clipped raster to file
    with rasterio.open(output_filepath, 'w', **clipped_meta) as dst:
        dst.write(clipped_image)

    print(f"✓ Clipped raster saved to {output_filepath.stem}")
    return output_filepath


def main():
    """Main workflow: clip reference layer to AOI, then resample to standard grid."""
    # Set up directory paths
    current_dir = Path.cwd()
    data_dir = current_dir / "Data"
    new_data_dir = data_dir / "New_Data"

    # Load area of interest (AOI)
    filepath_aoi = data_dir / "GIS" / "cambadio_catchment_aoi.shp"
    aoi_gdf = gpd.read_file(filepath_aoi)
    aoi_name = "cambodia_catchment"

    # Step 1: Clip GWT layer to AOI extent
    # filepath_ref_layer = data_dir / "Groundwater_table" / "globgm-wtd-ss.tif"
    # variable_name = "Groundwater_table"
    # clipped_filepath = clip_to_aoi(filepath_ref_layer, aoi_gdf, aoi_name, new_data_dir, variable_name)

    # Step 2: Resample clipped layer to standard resolution and grid
    # ref_filepath, ref_profile = resample_first_layer(
    #     clipped_filepath, new_data_dir, variable_name, aoi_gdf, aoi_name
    # )

    # Step 3: Download depth to water table layer from GEE
    variable_name = "groundwater_table"
    wtd_filepath = download_gee_layer(variable_name, aoi_gdf, aoi_name, new_data_dir)

    # # Step 4: Resample other layers
    # reference_layer_folder = new_data_dir / "reference_layer"
    # ref_filepath = [fp for fp in reference_layer_folder.rglob('*.tif')][0]  # Get the reference layer filepath

    # layer_filepaths = sorted([fp for fp in data_dir.rglob('*.tif') if ('GIS' not in fp.parts and 'New_Data' not in fp.parts)])

    # for layer_path in layer_filepaths:
    #     print(f"Resampling {layer_path.stem}")
    #     variable_name = layer_path.stem.split("_")[0].split(".")[0]  # Extract variable name from filename

    #     resample_other_layers(layer_path, variable_name, new_data_dir, ref_filepath, aoi_gdf, aoi_name)


if __name__ == "__main__":
    main()
