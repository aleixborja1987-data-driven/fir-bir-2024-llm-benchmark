# FIR/BIR 2024 LLM benchmark

Version 1.0.0. Version DOI: https://doi.org/10.5281/zenodo.24753668. This release accompanies *Benchmarking Open- and Closed-Weight Large Language Models on Spanish Specialized Health Examinations: A Comparative Performance Study*. It contains coded item-level observations, request telemetry, study settings, analysis code and statistical results for six models on the Spanish 2024 Pharmacy (FIR) and Biology (BIR) specialized training examinations. Each model completed each examination twice under each of two prompting strategies, item-wise and whole-exam. The 48 runs produced 10,080 answer positions, of which 9,600 were included in the official scoring analyses.

## Locate the examination-score confidence intervals

[`results/tables/bootstrap_official_200.csv`](results/tables/bootstrap_official_200.csv) contains one row per model, examination and prompting strategy (24 rows). `mean_score` is the mean examination score across the two replicates. `score_ci_low` and `score_ci_high` are the limits of its 95% confidence interval in examination points. The separate fields `acc_ci_low_pct` and `acc_ci_high_pct` give the interval for percentage accuracy. A correct answer earns one point, an incorrect answer loses one-third of a point and a blank earns zero points.

The 180 text-only and 20 image-containing FIR strata are available in [`bootstrap_fir_text_only_180.csv`](results/tables/bootstrap_fir_text_only_180.csv) and [`bootstrap_fir_image_20.csv`](results/tables/bootstrap_fir_image_20.csv). Confidence intervals use 10,000 percentile bootstrap resamples of questions, retaining both replicates within each question (seed 2026).

## Reproduce the analyses

Use Python 3.12. Install the pinned packages in an environment of your choice. From the release directory run:

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The command writes regenerated tables to a temporary directory, checks them against the 11 published statistical tables and prints the verification result. To retain the tables and the 10 plots, supply a separate output directory:

```sh
python reproduce.py --output reproduced --figures
```

The calculation runs offline after dependencies have been installed. Verification used Python 3.12.16, NumPy 2.3.5, pandas 2.2.3 and Matplotlib 3.10.8. The 11 regenerated statistical tables agreed with the original analysis at the supplied numerical tolerances. The 10 regenerated PNG figures matched the original figures pixel for pixel in this environment. SVG metadata and identifiers can vary between executions.

## Files and interpretation

| Location | Contents |
|---|---|
| `data/official_200_scored_items.csv` | Coded model choices, status flags and net points for the 9,600 scored responses. |
| `data/all_210_responses_rescored.csv` | Coded outcomes for all 210 positions in each run, including unused reserve items. |
| `data/reclassification_audit_*.csv` | Recorded answer-recovery and multiple-option recoding decisions. |
| `data/request_records.csv` and `data/run_manifest.csv` | Request-level telemetry and a condition index with completeness and retry counts. |
| `config/api_prices.csv` | Study-specific unit prices for reproducing historical cost estimates. |
| `results/tables/` | Eleven statistical tables and the historical generation configuration by condition. |
| `results/figures/` | Study-generated statistical plots in PNG and SVG formats, with captions. Figure numbering is local to this package. |
| `source_scripts/analysis/` | The original bootstrap implementation and the full historical extraction and scoring program, including parsing, item selection, scoring and token accounting. |
| `source_scripts/acquisition/` | The 23 historical acquisition scripts for 24 model–exam–strategy conditions. DeepSeek used the same whole-exam script for FIR and BIR. These programs build requests by reading external input files. |
| `analysis/` | Computation and plotting routines invoked by `reproduce.py`. |

DeepSeek V4 Pro received no FIR images under either strategy. The common text-only stratum supports comparisons on the same FIR items. For the other models, the whole-exam input could also contain images associated with other questions. Both FIR prompts for Kimi K2.6 described the residency as Clinical Physics. The wording is preserved in the [item-wise system message](source_scripts/acquisition/kimi/08_run_fir2024_kimi_k2_6_itemwise_images_nonthinking_2reps.py) and the [whole-exam user preamble](source_scripts/acquisition/kimi/08_run_fir2024_kimi_k2_6_whole_exam_images_nonthinking_2reps.py). Its recorded results retain this historical protocol deviation. The effect of that wording cannot be determined from the study runs. Grok's BIR item-wise source metadata also recorded a departure from the prespecified execution, reflected in the condition manifest and the coded audit.

The public analysis starts with the recorded coded responses. The acquisition programs and [`historical_scoring.py`](source_scripts/analysis/historical_scoring.py) are preserved for inspection. Running the historical acquisition requires separately obtained examination inputs, provider credentials and the original software environment. Running the historical extraction and scoring program requires the original private layout, records and keys. `reproduce.py` invokes the offline public analysis only. The selection of publication fields and the scope of the upstream audit are documented in [`docs/FIELD_AUDIT.md`](docs/FIELD_AUDIT.md). The source booklets, item text and images are available through the [Spanish Ministry of Health examination portal](https://fse.sanidad.gob.es/fseweb/#/principal/datosAnteriores/cuadernosExamen). Reuse terms for code and derived data are described in [`RIGHTS_AND_LICENSING.md`](RIGHTS_AND_LICENSING.md).
