# Saved MATLAB experiment results

The two main exported results tables are:

- `all_20_results.csv` — 5 benchmark scenes × 4 methods, full metrics.
- `method_summary.csv` — unweighted mean ROC-AUC, AP, and runtime.
- `robustness/parameter_sensitivity_summary.csv` — reported 7-configuration Airport-1 fixed/adaptive sensitivity values.

**Regenerate the full figure suite and per-scene threshold CSVs** by downloading the ABU MATLAB data, running `run_all_and_save.m`, and then `run_parameter_sensitivity.m`. The source scripts save all figures and outputs to the same local `results/` directory.

The GitHub repository intentionally prioritizes source and compact, reviewable numerical outputs; third-party MAT datasets, duplicate ZIP archives, and binary `results.mat` objects are not checked in.
