# Quantum ablation, CERT r4.2, training size 500 (re-run, threshold 0.5, 10 seeds x 5 folds)

baseline = main Hybrid-VQC pipeline at 0.5 (per-fold Optuna), from results/cert_r4.2/quantum_results.json; all other rows: fixed lr=0.010438, 40 epochs, batch 5.
Values in percent: mean ± population standard deviation (ddof=0) over the 50 test folds, as in all other tables of the paper.
n = number of test-fold observations (10 seeds x 5 outer folds); the training size is 500 for every row.

| Config | n | F1 | Recall | AUC | MCC | Params |
|---|---|---|---|---|---|---|
| baseline | 50 | 74.33 ± 5.24 | 77.00 ± 6.63 | 85.20 ± 4.38 | 56.54 ± 9.04 | 8848 |
| qubits_4 | 50 | 71.40 ± 5.13 | 74.00 ± 7.91 | 81.53 ± 4.78 | 51.79 ± 8.43 | 346 |
| qubits_6 | 50 | 73.90 ± 5.20 | 75.80 ± 7.91 | 84.55 ± 4.56 | 56.30 ± 8.56 | 1190 |
| qubits_9 | 50 | 75.38 ± 7.14 | 77.40 ± 9.60 | 86.34 ± 4.60 | 58.96 ± 10.37 | 8848 |
| layers_1 | 50 | 76.00 ± 5.05 | 78.60 ± 7.02 | 86.43 ± 4.24 | 59.52 ± 8.60 | 8821 |
| layers_3 | 50 | 75.48 ± 5.48 | 78.25 ± 8.17 | 85.95 ± 4.66 | 58.70 ± 9.00 | 8875 |
| post_none | 50 | 76.88 ± 6.01 | 78.80 ± 7.78 | 86.89 ± 4.39 | 61.23 ± 10.10 | 8769 |
| post_wide | 50 | 76.85 ± 5.34 | 78.75 ± 7.32 | 87.01 ± 4.12 | 61.16 ± 8.88 | 9112 |
| post_deep | 50 | 73.28 ± 11.67 | 74.85 ± 13.64 | 84.61 ± 6.77 | 56.91 ± 11.38 | 9064 |
| pre_hidden_32 | 50 | 76.25 ± 5.07 | 78.50 ± 6.67 | 86.44 ± 4.00 | 59.98 ± 9.03 | 17584 |
| pre_hidden_64 | 50 | 75.95 ± 5.10 | 76.10 ± 8.19 | 86.35 ± 4.59 | 60.49 ± 7.93 | 34512 |
| pca_8 | 50 | 71.26 ± 5.88 | 73.80 ± 7.64 | 81.59 ± 4.75 | 51.38 ± 10.02 | 4752 |
