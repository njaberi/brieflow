from lib.shared.file_utils import get_filename
from lib.shared.target_utils import map_outputs, outputs_to_targets


PHENOTYPE_FP = ROOT_FP / "phenotype"

# determine feature eval outputs per well based on well-specific channel names
eval_features_by_well = {
    well_key: [f"cell_{ch}_min" for ch in names]
    for well_key, names in config["phenotype"]["channel_names_by_well"].items()
}

PHENOTYPE_OUTPUTS = {
    "apply_ic_field_phenotype": [
        PHENOTYPE_FP
        / "images"
        / get_filename(
            {"plate": "{plate}", "well": "{well}", "tile": "{tile}"},
            "illumination_corrected",
            "tiff",
        ),
    ],
    "align_phenotype": [
        PHENOTYPE_FP
        / "images"
        / get_filename(
            {"plate": "{plate}", "well": "{well}", "tile": "{tile}"}, "aligned", "tiff"
        ),
    ],
    "segment_phenotype": [
        PHENOTYPE_FP
        / "images"
        / get_filename(
            {"plate": "{plate}", "well": "{well}", "tile": "{tile}"}, "nuclei", "tiff"
        ),
        PHENOTYPE_FP
        / "images"
        / get_filename(
            {"plate": "{plate}", "well": "{well}", "tile": "{tile}"}, "cells", "tiff"
        ),
        PHENOTYPE_FP
        / "tsvs"
        / get_filename(
            {"plate": "{plate}", "well": "{well}", "tile": "{tile}"},
            "segmentation_stats",
            "tsv",
        ),
    ],
    "identify_cytoplasm": [
        PHENOTYPE_FP
        / "images"
        / get_filename(
            {"plate": "{plate}", "well": "{well}", "tile": "{tile}"},
            "identified_cytoplasms",
            "tiff",
        ),
    ],
    "extract_phenotype_info": [
        PHENOTYPE_FP
        / "tsvs"
        / get_filename(
            {"plate": "{plate}", "well": "{well}", "tile": "{tile}"},
            "phenotype_info",
            "tsv",
        ),
    ],
    "combine_phenotype_info": [
        PHENOTYPE_FP
        / "parquets"
        / get_filename(
            {"plate": "{plate}", "well": "{well}"}, "phenotype_info", "parquet"
        ),
    ],
    "extract_phenotype_cp": [
        PHENOTYPE_FP
        / "tsvs"
        / get_filename(
            {"plate": "{plate}", "well": "{well}", "tile": "{tile}"},
            "phenotype_cp",
            "tsv",
        ),
    ],
    "merge_phenotype_cp": [
        PHENOTYPE_FP
        / "parquets"
        / get_filename(
            {"plate": "{plate}", "well": "{well}"}, "phenotype_cp", "parquet"
        ),
        PHENOTYPE_FP
        / "parquets"
        / get_filename(
            {"plate": "{plate}", "well": "{well}"}, "phenotype_cp_min", "parquet"
        ),
    ],
    "eval_segmentation_phenotype": [
        PHENOTYPE_FP
        / "eval"
        / "segmentation"
        / get_filename({"plate": "{plate}"}, "segmentation_overview", "tsv"),
        PHENOTYPE_FP
        / "eval"
        / "segmentation"
        / get_filename({"plate": "{plate}"}, "cell_density_heatmap", "tsv"),
        PHENOTYPE_FP
        / "eval"
        / "segmentation"
        / get_filename({"plate": "{plate}"}, "cell_density_heatmap", "png"),
    ],
}

# Build concrete per-well eval_features targets directly (no wildcard expansion needed)
# well_key format is "{plate}_{well}" matching phenotype_wildcard_combos
EVAL_FEATURES_TARGETS = [
    str(PHENOTYPE_FP / "eval" / "features" / get_filename(
        {"plate": plate, "well": well}, f"{feature}_heatmap", ext
    ))
    for plate_well, features in eval_features_by_well.items()
    for plate, well in [plate_well.split("_", 1)]
    for feature in features
    for ext in ["tsv", "png"]
]

PHENOTYPE_OUTPUT_MAPPINGS = {
    "apply_ic_field_phenotype": temp,
    "align_phenotype": None,
    "segment_phenotype": None,
    "identify_cytoplasm": temp,
    "extract_phenotype_info": temp,
    "combine_phenotype_info": None,
    "extract_phenotype_cp": temp,
    "merge_phenotype_cp": None,
    "eval_segmentation_phenotype": None,
}

# TODO: test and implement segmentation paramsearch for updated brieflow setup
# if config["phenotype"]["mode"] == "segment_phenotype_paramsearch":
#     PHENOTYPE_OUTPUTS.update(
#         {
#             "segment_phenotype_paramsearch": [
#                 PHENOTYPE_FP
#                 / "paramsearch"
#                 / "images"
#                 / get_filename(
#                     {"well": "{well}", "tile": "{tile}"},
#                     f"paramsearch_nd{'{nuclei_diameter}'}_cd{'{cell_diameter}'}_ft{'{flow_threshold}'}_cp{'{cellprob_threshold}'}_nuclei",
#                     "tiff",
#                 ),
#                 PHENOTYPE_FP
#                 / "paramsearch"
#                 / "images"
#                 / get_filename(
#                     {"well": "{well}", "tile": "{tile}"},
#                     f"paramsearch_nd{'{nuclei_diameter}'}_cd{'{cell_diameter}'}_ft{'{flow_threshold}'}_cp{'{cellprob_threshold}'}_cells",
#                     "tiff",
#                 ),
#                 PHENOTYPE_FP
#                 / "paramsearch"
#                 / "tsvs"
#                 / get_filename(
#                     {"well": "{well}", "tile": "{tile}"},
#                     f"paramsearch_nd{'{nuclei_diameter}'}_cd{'{cell_diameter}'}_ft{'{flow_threshold}'}_cp{'{cellprob_threshold}'}_segmentation_stats",
#                     "tsv",
#                 ),
#             ],
#             "summarize_segment_phenotype_paramsearch": [
#                 PHENOTYPE_FP / "paramsearch" / "summary" / "segmentation_summary.tsv",
#                 PHENOTYPE_FP / "paramsearch" / "summary" / "segmentation_grouped.tsv",
#                 PHENOTYPE_FP
#                 / "paramsearch"
#                 / "summary"
#                 / "segmentation_evaluation.txt",
#                 PHENOTYPE_FP / "paramsearch" / "summary" / "segmentation_panel.png",
#             ],
#         }
#     )

#     PHENOTYPE_OUTPUT_MAPPINGS.update(
#         {
#             "segment_phenotype_paramsearch": None,
#             "summarize_segment_phenotype_paramsearch": None,
#         }
#     )

#     PHENOTYPE_WILDCARDS.update(
#         {
#             "nuclei_diameter": config["phenotype"]["paramsearch"]["nuclei_diameter"],
#             "cell_diameter": config["phenotype"]["paramsearch"]["cell_diameter"],
#             "flow_threshold": config["phenotype"]["paramsearch"]["flow_threshold"],
#             "cellprob_threshold": config["phenotype"]["paramsearch"][
#                 "cellprob_threshold"
#             ],
#         }
#     )


PHENOTYPE_OUTPUTS_MAPPED = map_outputs(PHENOTYPE_OUTPUTS, PHENOTYPE_OUTPUT_MAPPINGS)

PHENOTYPE_TARGETS_ALL = outputs_to_targets(
    PHENOTYPE_OUTPUTS, phenotype_wildcard_combos, PHENOTYPE_OUTPUT_MAPPINGS
)

PHENOTYPE_TARGETS_ALL += EVAL_FEATURES_TARGETS