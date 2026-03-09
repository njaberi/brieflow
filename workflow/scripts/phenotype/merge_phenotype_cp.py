import pandas as pd
from joblib import Parallel, delayed


# Define function to read df tsv files
def get_file(f):
    try:
        return pd.read_csv(f, sep="\t")
    except pd.errors.EmptyDataError:
        pass


# Load, concatenate, and save the phenotype CellProfiler data
arr_reads = Parallel(n_jobs=snakemake.threads)(
    delayed(get_file)(file) for file in snakemake.input
)
phenotype_cp = pd.concat(arr_reads)
phenotype_cp.to_parquet(snakemake.output[0])


# Create subset of features
# Add bounds for each channel
bounds_features = [f"nucleus_bounds_{i}" for i in range(4)]

# Add minimum intensity feature for each channel
well_params = snakemake.params.well_params
channel_min_features = [
    f"nucleus_{channel}_min" for channel in well_params["channel_names"]
]
# Final features
phenotype_cp_min_features = [
    "plate",
    "well",
    "tile",
    "label",
    "nucleus_i",
    "nucleus_j",
]
phenotype_cp_min_features.extend(bounds_features + channel_min_features)

# Save subset of features
phenotype_cp_min = phenotype_cp[phenotype_cp_min_features]
phenotype_cp_min.to_parquet(snakemake.output[1])
