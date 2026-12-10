# Five-method hyperspectral anomaly detection — MATLAB

This repository contains an unsupervised analysis of five public Airport–Beach–Urban (ABU) scenes using:

1. Regularized RX;
2. Ridge-regularized low-rank reconstruction residual;
3. Fixed group-sparse decomposition;
4. RX-guided adaptive group-sparse decomposition;
5. Gaussian/RBF One-Class SVM (OC-SVM).

The same four-neighbor Markov score refinement can be applied to each detector. The one-class SVM is **not** a supervised binary classifier. The binary ABU ground-truth masks are used for retrospective evaluation only.

## Requirements
- MATLAB R2023b (or a compatible version)
- Statistics and Machine Learning Toolbox, including `fitcsvm`
- Five ABU `.mat` files (variables `data` and `map`) in `data/`:
  `abu-airport-1.mat`, `abu-airport-2.mat`, `abu-beach-2.mat`, `abu-urban-1.mat`, `abu-urban-3.mat`

Dataset: https://github.com/sxt1996/Airport-Beach-Urban-ABU

## Reproduction
From the repository root in MATLAB:

```matlab
run('tests/run_smoke_test.m')
run('tests/run_svm_smoke_test.m')
run_svm_and_compare
```

The batch job writes:
- `results_svm/all_50_results.csv`: five scenes × five methods × original/Markov;
- `results_svm/five_method_summary.csv`: five-scene arithmetic averages;
- Per-scene `five_method_metrics.csv` and `svm_results.mat`.

The saved benchmark summary from the team MATLAB run is tracked in `results_svm/five_method_summary.csv`. This GitHub branch has not been independently executed in MATLAB in this environment. Re-run and compare the outputs before merging for submission.

## Settings
The OC-SVM uses a deterministic unlabeled subset of at most 2,000 spectra, Gaussian kernel with automatic scale, outlier fraction 0.05, and seed 42. Markov uses a restart weight of 0.85 and five iterations. No labels enter either model.

## Interpretation
Mean ROC-AUC winner: One-Class SVM + Markov, 0.94251.
Mean AP winner: Fixed group-sparse + Markov, 0.24059.
Neither result establishes statistically significant generalization to unseen scenes or guarantees fewer false candidate regions.

## Repository workflow
This code is staged on `feature/final-five-method-svm`; review its pull request and compare against the local ZIP before merging. MATLAB datasets and large generated figures may be kept in the reproducibility archive rather than committed to Git.
