# A³SOD — Hyperspectral Anomaly Detection

**Unsupervised Detection and Localization of Spectral Anomalies in Airborne Hyperspectral Scenes Using Adaptive Group-Sparse Optimization**

A MATLAB R2023b course research project comparing four unsupervised spectral anomaly detectors on five real Airport–Beach–Urban (ABU) benchmark scenes. The output is an anomaly score heatmap and candidate regions for human inspection; this is **not** semantic object classification or a live surveillance system.

## Methods

1. **RX detector:** regularized covariance-normalized Mahalanobis distance.
2. **Low-rank residual:** ridge-regularized factorization by alternating least squares; score is reconstruction residual norm.
3. **Fixed group sparsity:** factorized background plus row-wise group-sparse anomaly residual with equal penalties.
4. **RX-guided adaptive group sparsity:** same sparse model, but smaller group penalties for pixels with higher RX ranks.

For methods 3 and 4, the factorized objective is

```text
min_{U,V,S} 0.5 ||X-U V' - S||_F^2
          + (gamma/2)(||U||_F^2 + ||V||_F^2)
          + lambda sum_i w_i ||S_i||_2
```

The experiment holds rank, ridge regularization, sparsity strength, initialization, and stopping rules common for the fixed and adaptive sparse models; only `w_i` changes. This factorized objective is nonconvex; a decreasing objective does not establish a globally optimal solution.

## Source files

| File | Purpose |
| --- | --- |
| `run_a3sod.m` | Four detectors, metric evaluation, region extraction, figures |
| `run_all_and_save.m` | Runs 4 methods × 5 scenes; saves combined CSV and charts |
| `run_parameter_sensitivity.m` | Airport-1 rank/ridge/sparsity parameter sweep |
| `tests/run_smoke_test.m` | Synthetic end-to-end functional check |

## Dataset

Data are from the public [ABU hyperspectral anomaly benchmark](https://github.com/sxt1996/Airport-Beach-Urban-ABU).

Download these five files from the benchmark source (or your approved existing local copy), retaining their original names:

- `abu-airport-1.mat`
- `abu-airport-2.mat`
- `abu-beach-2.mat`
- `abu-urban-1.mat`
- `abu-urban-3.mat`

Place them inside the local `data/` folder. These large third-party datasets are intentionally **not included in GitHub**; follow the upstream attribution and redistribution terms. Each MAT file must contain numeric `data` (height × width × bands) and binary `map` (height × width).

## Run in MATLAB

Open the project directory as MATLAB's current folder, or open any of the scripts from its location and click Run.

```matlab
run('tests/run_smoke_test.m')         % synthetic functional test
run('run_all_and_save.m')             % 20 benchmark evaluations
run('run_parameter_sensitivity.m')    % seven configurations on Airport-1
```

If the data files are not found in `data/`, the runners can prompt you to select the folder containing the downloaded data. Do not use the benchmark's ground-truth masks to select hyperparameters.

**Default settings:** rank=8, ridge=0.05, at most 40 alternating updates, relative objective change tolerance 1e-5, a 1% inspection fraction, and minimum region area of 2 pixels. The group penalty magnitude is 0.75 × the median low-rank residual by default.

## Evaluation and generated outputs

Outputs are written to `results/` and include:

- `all_20_results.csv`: per-scene, per-method ROC-AUC, AP, detection metrics and runtime
- `method_summary.csv`: unweighted average metrics over the five scenes
- `<scene>/metrics.csv` and `<scene>/threshold_sensitivity.csv`: scene-level metrics, at top 0.5%, 1%, 2%, and 5% score fractions
- `<scene>/comparison.png`, `flagged_regions.png`, `optimization.png`: generated figures
- `robustness/parameter_sensitivity.csv`: one-factor-at-a-time Airport-1 study

Ground truth is used **only after inference** to evaluate rankings and regions. The raw top-score mask and post-filtering mask have separately reported measures. A bounding box with any overlap against an annotated pixel is an inspection diagnostic, not object detection accuracy.

## Measured five-scene results (MATLAB R2023b)

| Method | Mean ROC-AUC | Mean average precision |
| --- | ---: | ---: |
| RX | 0.92123 | 0.20014 |
| Low-rank residual | 0.91622 | 0.19943 |
| Fixed group sparsity | 0.92288 | **0.23624** |
| RX-guided adaptive group sparsity | **0.92674** | 0.23090 |

Adaptive group sparsity has a slightly higher mean ROC-AUC, while fixed sparsity yields higher mean AP. Neither method dominates across all scenes or thresholds. These are descriptive benchmark findings, not statistical evidence of universal superiority. Runtime depends on hardware and was measured during the MATLAB runs.

## Limitations

The benchmark is scene-wise and unsupervised, rather than an evaluation of cross-sensor generalization. RX-derived weights may inherit biases from mixed backgrounds. Threshold fractions are inspection heuristics, not calibrated false-alarm guarantees. A single-scene sensitivity sweep is not general robustness proof. ADMM, spatial regularization, and clustering are potential future extensions.

## Related literature

- Reed and Yu (1990), *Adaptive multiple-band CFAR detection*, DOI: [10.1109/29.60107](https://doi.org/10.1109/29.60107).
- Yuan and Lin (2006), *Model selection and estimation in regression with grouped variables*, DOI: [10.1111/j.1467-9868.2005.00532.x](https://doi.org/10.1111/j.1467-9868.2005.00532.x).
- Lian et al. (2023), *Weighted sparseness-based anomaly detection for hyperspectral imagery*, DOI: [10.3390/s23042055](https://doi.org/10.3390/s23042055).

The code is a transparent educational comparative implementation; citations motivate techniques but are not claims that published algorithms were reproduced identically.


## Markov spatial refinement (experimental extension)

The original four detectors are unchanged. An optional, **unlabeled**
Markov-chain-based spectral/spatial score-refinement stage uses four-neighbor
transition weights and a restart term:

`s(t+1) = alpha*s(0) + (1-alpha)*P*s(t)`

The implementation is in `markov_refine_scores.m`, integrated into
`run_a3sod.m` using `markovEnabled`, `markovAlpha` (default 0.85), and
`markovIterations` (default 5). Each output reports scores and comparison
metrics for the original and refined versions separately.

### Run the comparison

1. Download five publicly available ABU scenes (dataset link below) and put
   their `.mat` files in `data/`, or select the dataset folder when prompted.
2. In MATLAB, set the Current Folder to this repository's root.
3. Run `run('tests/run_smoke_test.m')`.
4. Run `run_all_and_save`.

New outputs in `results/` include:
- `markov_all_40_results.csv`: five scenes times four detectors times two versions.
- `markov_method_summary.csv`: mean ROC-AUC, AP, top-1% precision and runtime.
- Per-scene `markov_metrics.csv`, `markov_threshold_sensitivity.csv`,
  and `markov_comparison.png`.

The module uses only standardized spectra and original anomaly scores;
ground-truth labels are **not used for refinement**. It may smooth away real
single-pixel anomalies, so results must be compared using the same held-out
reference masks, selection budgets, and region filters. Any improvement is
specific to the tested scenes and metrics, not a universal guarantee.

**Note:** MATLAB is not available in this GitHub connection for execution.
This branch was integrated against the existing source and includes a smoke
test, but the current branch should be rerun in MATLAB before merging.

**ABU scenes:** https://github.com/sxt1996/Airport-Beach-Urban-ABU

