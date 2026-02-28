import pandas as pd
from pathlib import Path

from lib.phenotype.eval_features import plot_feature_heatmap
from lib.shared.file_utils import get_filename


# Load phenotype CP processing files
phenotype_cp_min = pd.read_parquet(snakemake.input[0])

# Output directory is the same folder as the sentinel file
output_dir = Path(snakemake.output[0]).parent
plate = snakemake.wildcards.plate
well = snakemake.wildcards.well

# Generate and save feature heatmaps
min_feature_names = [col for col in phenotype_cp_min.columns if col.endswith("_min")]
for feature_name in min_feature_names:
    df_summary_one, fig = plot_feature_heatmap(
        phenotype_cp_min, feature=feature_name, shape="6W_ph", return_summary=True
    )

    tsv_path = output_dir / get_filename({"plate": plate, "well": well}, f"{feature_name}_heatmap", "tsv")
    png_path = output_dir / get_filename({"plate": plate, "well": well}, f"{feature_name}_heatmap", "png")

    df_summary_one.to_csv(tsv_path, index=False, sep="\t")
    fig.savefig(png_path)

# Write sentinel file to signal completion
open(snakemake.output[0], "w").close()
