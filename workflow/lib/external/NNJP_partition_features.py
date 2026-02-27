import numpy as np
import mahotas as mh
from skimage.filters import threshold_otsu
from skimage.morphology import binary_dilation, binary_erosion
import skimage.measure
from collections.abc import Iterable

# Import CP features we want to use
from lib.external.cp_emulator import (
    intensity_features_multichannel,
    correlation_features_multichannel,
    shape_features,
)


#~~~~~~~~~~~~~~~~~~~~~~~ functions for partition measurements ~~~~~~~~~~~~~~~~~~~~~
def get_pc(dense_antibody, dilute_antibody):
  #use dense and dilute signals to calculate PC if both finite and dilute not 0
  if np.isfinite(dense_antibody) and np.isfinite(dilute_antibody) and dilute_antibody != 0:
    pc = dense_antibody / dilute_antibody
  else:
    pc = np.nan
  return pc

def get_dense_dilute(img, mask_dense, mask_dilute):
  #dense and dilute pixels
  dense_pixels = img[mask_dense]
  dilute_pixels = img[mask_dilute]

  #get dense and dilute values, if the phases exist
  dense_antibody  = np.percentile(dense_pixels,90) if dense_pixels.size else np.nan
  dilute_antibody = np.percentile(dilute_pixels,50) if dilute_pixels.size else np.nan

  return dense_antibody, dilute_antibody

def norm_and_project(regionprop_object, channels, norm_perc=99.9,ignore_val=65535):
    """Normalize and project specified channels within a regionprops object.

    Args:
        regionprop_object: regionprops object with multichannel intensity_image
        channels: list of channel indices to project
        norm_perc: percentile for normalization
        ignore_val: val that is impossible/means 
                    something else (like pixels outside of aligned area),
                    will be excluded for max-norm before projection.

    Returns:
        2D projected image
    """

    to_project = []
    
    for channel in channels:
        img = regionprop_object.intensity_image[:,:,channel]

        valid_pixels = img[img < ignore_val]
        if valid_pixels.size > 0:
            max_sig = np.percentile(valid_pixels, norm_perc)
        else:
            max_sig = 0

        if max_sig > 0:
            normalized = np.clip(img / max_sig, 0, 1)
        else: #avoid division by 0
            normalized = np.zeros_like(img, dtype=float)
        to_project.append(normalized/len(channels))

    return np.sum(to_project, axis=0)

def get_masks_img(projected,region, erode = True):
    """Get dense and dilute masks for a regionprops region within a projected image."""
    
    pixels = projected[region.image]
    if pixels.size==0:
        empty = np.zeros(region.image.shape, dtype=bool)
        return empty, empty

    #first pass otsu mask
    otsu_mask = (projected > threshold_otsu(pixels)) & region.image
    otsu_mask = mh.close_holes(otsu_mask) & region.image

    #erode to get dense and dilate to get dilute
    if erode:
         #erode mask to get dense
        mask_dense = binary_erosion(otsu_mask)
        
        #dilate mask to get dilute
        mask_dilute = binary_dilation(otsu_mask)
        mask_dilute = ~mask_dilute & region.image

    elif not erode: 
        mask_dense = otsu_mask.copy()
        mask_dilute = ~mask_dense & region.image

    return mask_dense, mask_dilute

def get_partition_metrics(regionprops_obj, testing=False):
    """Takes in a multichannel regionprops object (nucleus), calculates dense and dilute masks on projection of all channels.
    Then calculates partition metrics for each channel using these masks.
    Returns a dictionary. each metric is a key, and values are a list of that metric for each channel.
    

    Standalone function for notebook use. Returns dict of lists.
    
    Args:
        region: multichannel regionprops object
    """
    #get channels to project
    nchannels = regionprops_obj.intensity_image.shape[-1]
    all_channels = list(range(nchannels))
    
    #initialize storage lists
    dense_vals, dilute_vals, pc_vals, cv_vals = [],[],[],[] #lists to contain all channel info for this cell

    #borders that are clipped in any channel have been set to 65535. 
    #which should not appear in normal images which are background subtracted.
    #skip these cells, since these pixels will affect segmentation
    skip = False
    if np.any(regionprops_obj.intensity_image == 65535):
        skip = True
        pad = np.full(nchannels,np.nan)
        dense_vals.extend(pad)
        dilute_vals.extend(pad)
        pc_vals.extend(pad)
        cv_vals.extend(pad)

    #extract partitioning phenotypes
    else:
        #normalize and project across channels
        projected = norm_and_project(regionprops_obj, all_channels)
        
        #get masks from projection
        mask_dense, mask_dilute = get_masks_img(projected,regionprops_obj)

        #loop over channels
        for channel in all_channels:
            cell_box = regionprops_obj.intensity_image[:,:,channel]
            
            #get partitioning
            dense_antibody, dilute_antibody = get_dense_dilute(cell_box, mask_dense, mask_dilute)
            pc = get_pc(dense_antibody, dilute_antibody)

            #cv
            pixels = cell_box[regionprops_obj.image]
            cv = np.std(pixels)/np.mean(pixels) if pixels.size else np.nan

            #store data for each channel in regionprops_obj
            cv_vals.append(cv)
            dense_vals.append(dense_antibody)
            dilute_vals.append(dilute_antibody)
            pc_vals.append(pc)
    
    out_dict = {"dense_intensities": dense_vals,
            "dilute_intensities": dilute_vals,
            "coefficients of variation": cv_vals,
            "Partition Coefficients": pc_vals}

    if testing and not skip:
        out_dict['dense mask']=mask_dense
        out_dict['dilute mask'] = mask_dilute    

    return out_dict

def partition_features_wrapper(r):
    """Wrapper for feature_table_multichannel compatibility.
    
    Returns flattened array: [pc_ch0, pc_ch1, ..., dense_ch0, ..., dilute_ch0, ..., cv_ch0, ...]
    """
    metrics = get_partition_metrics(r)
    return np.array([
        metrics["dense_intensities"],
        metrics["dilute_intensities"],
        metrics["Partition Coefficients"],
        metrics["coefficients of variation"],
    ]).flatten()

#~~~~~~~~~~~~~~~~~~~~~~~ feature and column mappers for partition measurements ~~~~~~~~~~~~~~~~~~~~~
partition_features_multichannel = {
    "partition": partition_features_wrapper, 
}

partition_columns_multichannel = {
    "partition": [
        "partitioning_dense_intensity",
        "partitioning_dilute_intensity",
        "partitioning_partition_coefficient",
        "partitioning_coefficient_of_variation",
    ],
}

#~~~~~~~~~~~~~~~~~~~~~~~ functions exclusively for cp measurements ~~~~~~~~~~~~~~~~~~~~~
def create_phase_regionprops(mask, intensity_image):
    """Convert a boolean mask into a regionprops object.

    Treats all True pixels as a single region (label=1), even if spatially
    disconnected. This allows extracting features on the "dense phase" or
    "dilute phase" as unified entities.

    Args:
        mask: Boolean mask (2D array within nucleus bbox)
        intensity_image: Multichannel intensity data (H x W x C)

    Returns:
        regionprops object or None if mask is empty
    """
    if np.sum(mask) == 0:
        return None

    # Create labeled mask (all True pixels get label=1)
    labeled_mask = mask.astype(np.uint16)

    # Create regionprops with multichannel intensity
    # Note: skimage.measure.regionprops expects intensity_image in format (rows, cols, channels)
    # which matches our intensity_image format
    regions = skimage.measure.regionprops(
        labeled_mask,
        intensity_image=intensity_image
    )

    # Should have exactly one region (label=1)
    if len(regions) == 1:
        return regions[0]
    else:
        return None

def extract_partition_cp_features(regionprops_obj):
    """Extract comprehensive CP features from dense and dilute phases.

    Creates synthetic regionprops for dense/dilute masks and extracts:
    - Intensity features (per channel)
    - Correlation features (per channel pair)
    - Shape features (phase morphology)
    - Fragmentation metrics (connectivity)

    Column names use dense_/dilute_ prefixes. The nucleoli_ prefix is added
    by the orchestrator.

    Args:
        regionprops_obj: Nucleus regionprops with multichannel intensity_image

    Returns:
        dict with feature names as keys and values/arrays as values
    """

    # Get channels
    nchannels = regionprops_obj.intensity_image.shape[-1]
    all_channels = list(range(nchannels))

    def make_nan_results(phase=None):
        """Generate NaN results for specified phase, or both if phase is None."""
        r = {}
        phases = [phase] if phase else ['dense', 'dilute']
        
        for p in phases:
            for feat_name, feat_func in intensity_features_multichannel.items():
                val = feat_func(regionprops_obj)
                r[f'{p}_intensity_{feat_name}'] = np.full(len(val), np.nan) if isinstance(val, Iterable) else np.nan
            for feat_name, feat_func in correlation_features_multichannel.items():
                val = feat_func(regionprops_obj)
                r[f'{p}_correlation_{feat_name}'] = np.full(len(val), np.nan) if isinstance(val, Iterable) else np.nan
            for feat_name, feat_func in shape_features.items():
                val = feat_func(regionprops_obj)
                r[f'{p}_shape_{feat_name}'] = np.full(len(val), np.nan) if isinstance(val, Iterable) else np.nan
            r[f'{p}_fragmentation'] = np.array([0, 0, np.nan, np.nan])
        
        return r
    
    #skip region if any channel is touching the edge
    if np.any(regionprops_obj.intensity_image == 65535):
        return make_nan_results()
    
    # Generate dense and dilute masks
    projected = norm_and_project(regionprops_obj, all_channels)
    mask_dense, mask_dilute = get_masks_img(projected, regionprops_obj, erode = False)

    # Get intensity data (already in H x W x C format from regionprops)
    intensity_data = regionprops_obj.intensity_image

    #initialize data
    results = {}

    # === DENSE PHASE ===
    if np.sum(mask_dense) > 0:
        # Create unified dense phase regionprops
        dense_region = create_phase_regionprops(mask_dense, intensity_data)

        if dense_region is not None:
            # Extract intensity features (per-channel)
            for feat_name, feat_func in intensity_features_multichannel.items():
                results[f'dense_intensity_{feat_name}'] = feat_func(dense_region)

            # Extract correlation features (per-channel pair)
            for feat_name, feat_func in correlation_features_multichannel.items():
                results[f'dense_correlation_{feat_name}'] = feat_func(dense_region)

            # Extract shape features (morphology of dense phase)
            for feat_name, feat_func in shape_features.items():
                results[f'dense_shape_{feat_name}'] = feat_func(dense_region)

            # Add fragmentation metrics
            #TODO: do we want region stats to be eroded or not
            dense_labeled = skimage.measure.label(mask_dense)
            num_regions = len(np.unique(dense_labeled)) - 1  # -1 for background

            if num_regions > 0:
                region_sizes = [np.sum(dense_labeled == i) for i in range(1, num_regions + 1)]
                largest_fraction = max(region_sizes) / sum(region_sizes) if sum(region_sizes) > 0 else 0
                mean_size = np.mean(region_sizes)
            else:
                largest_fraction = 0
                mean_size = 0

            results['dense_fragmentation'] = np.array([
                num_regions,
                np.sum(mask_dense),  # total_area
                largest_fraction,
                mean_size,
            ])
        else: results.update(make_nan_results(phase='dense'))
    else: results.update(make_nan_results(phase='dense'))

    # === DILUTE PHASE ===
    if np.sum(mask_dilute) > 0:
        dilute_region = create_phase_regionprops(mask_dilute, intensity_data)

        if dilute_region is not None:
            # Extract intensity features (per-channel)
            for feat_name, feat_func in intensity_features_multichannel.items():
                results[f'dilute_intensity_{feat_name}'] = feat_func(dilute_region)

            # Extract correlation features (per-channel pair)
            for feat_name, feat_func in correlation_features_multichannel.items():
                results[f'dilute_correlation_{feat_name}'] = feat_func(dilute_region)

            # Extract shape features
            for feat_name, feat_func in shape_features.items():
                results[f'dilute_shape_{feat_name}'] = feat_func(dilute_region)

            # Add fragmentation metrics
            dilute_labeled = skimage.measure.label(mask_dilute)
            num_regions = len(np.unique(dilute_labeled)) - 1

            if num_regions > 0:
                region_sizes = [np.sum(dilute_labeled == i) for i in range(1, num_regions + 1)]
                largest_fraction = max(region_sizes) / sum(region_sizes) if sum(region_sizes) > 0 else 0
                mean_size = np.mean(region_sizes)
            else:
                largest_fraction = 0
                mean_size = 0

            results['dilute_fragmentation'] = np.array([
                num_regions,
                np.sum(mask_dilute),  # total_area
                largest_fraction,
                mean_size,
            ])
        else: results.update(make_nan_results(phase='dilute'))
    else: results.update(make_nan_results(phase='dilute'))

    return results

def partition_cp_features_wrapper(r):
    """Wrapper for feature_table_multichannel compatibility.

    Extracts CP features from dense/dilute phases and returns as flattened array.
    The order of features in the output must match the column mapping in
    make_partition_cp_column_map.

    Returns:
        Flattened numpy array of all features
    """
    features_dict = extract_partition_cp_features(r)

    # Flatten to array (order matters for column mapping!)
    # Order must match make_partition_cp_column_map:
    # For each phase (dense, then dilute):
    # 1. Intensity features (per-channel)
    # 2. Correlation features (per-channel pair)
    # 3. Shape features
    # 4. Fragmentation

    result = []

    for phase in ['dense', 'dilute']:
        # Intensity features (per-channel)
        # Uses insertion order of intensity_features_multichannel - must match make_partition_cp_column_map
        for feat_name in intensity_features_multichannel.keys():
            val = features_dict.get(f'{phase}_intensity_{feat_name}', np.nan)
            if isinstance(val, Iterable):
                result.extend(np.array(val).flatten())
            else:
                result.append(val)

        # Correlation features (per-channel pair)
        # Uses insertion order of correlation_features_multichannel - must match make_partition_cp_column_map
        for feat_name in correlation_features_multichannel.keys():
            val = features_dict.get(f'{phase}_correlation_{feat_name}', np.nan)
            if isinstance(val, Iterable):
                result.extend(np.array(val).flatten())
            else:
                result.append(val)

        # Shape features
        # Uses insertion order of shape_features - must match make_partition_cp_column_map
        for feat_name in shape_features.keys():
            val = features_dict.get(f'{phase}_shape_{feat_name}', np.nan)
            if isinstance(val, Iterable):
                result.extend(np.array(val).flatten())
            else:
                result.append(val)

        # Fragmentation
        frag = features_dict.get(f'{phase}_fragmentation', np.array([np.nan] * 4))
        result.extend(frag)

    return np.array(result)

#~~~~~~~~~~~~~~~~~~~~~~~ feature and column mappers for cp measurements ~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# Feature dictionary for partition CP features
partition_cp_features_multichannel = {
    "partition_cp": partition_cp_features_wrapper,
}

# Column mapping will be generated dynamically in extract_phenotype_cp_multichannel.py
# based on the actual channels used
partition_cp_columns_multichannel = {
    # This is populated by make_partition_cp_column_map in the orchestrator
}