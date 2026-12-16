# Scientific Model Comparison & Evaluation Report: `reference_scientific_comparison_60`

- **Dataset / Version:** `reference_cable_60` (`v1.0.0`)
- **Waveform Preprocessing Source:** `raw`
- **Shared Split Sizes:** train=36, val=12, test=12
- **Split Signature (SHA-256):** `758bbcd97f86f3b3eacc69a885cb637c5d9b1f3d65062a9cd72b5042b34ea89f`

> **Methodological Integrity Disclaimer:** Baseline metrics are evaluated on this project's synthetic Python pi-cascade dataset and scenario-grouped split. They do NOT reproduce the base paper's original dataset or exact published numbers unless identical source data and evaluation protocols are used.

## 1. Overall Model Comparison (Identical Test Split)

| model_name | model_family | accuracy | macro_precision | macro_recall | macro_f1 | mae_km | rmse_km | r2_score | max_error_km | high_r_f1 | cable_health_f1 | total_parameters | artifact_size_mb | single_sample_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rf_baseline | traditional_ml | 0.6667 | 0.5833 | 0.6667 | 0.6111 | 2.2177 | 2.6362 | 0.1492 | 3.9857 | 1.0000 | 1.0000 | N/A | 0.0000 | 110.1489 |
| svm_baseline | traditional_ml | 0.5000 | 0.4583 | 0.5000 | 0.4444 | 2.2177 | 2.6362 | 0.1492 | 3.9857 | 0.6667 | 1.0000 | N/A | 0.0000 | 36.6429 |
| rf_svm_ensemble_baseline | traditional_ml | 0.6667 | 0.5833 | 0.6667 | 0.6111 | 2.2177 | 2.6362 | 0.1492 | 3.9857 | 1.0000 | 1.0000 | N/A | 0.0000 | 54.9817 |
| 1d_cnn | deep_learning | 0.1667 | 0.0556 | 0.1667 | 0.0833 | 2.6005 | 2.9109 | -0.0373 | 4.2316 | 0.0000 | 0.0000 | 70599.0000 | 0.2870 | 1.9628 |
| bilstm_only | deep_learning | 0.2500 | 0.1444 | 0.2500 | 0.1810 | 2.7032 | 3.0725 | -0.1557 | 4.6074 | 0.0000 | 0.0000 | 170195.0000 | 0.6653 | 13.2702 |
| cnn_bilstm | deep_learning | 0.1667 | 0.0667 | 0.1667 | 0.0952 | 2.6485 | 2.9731 | -0.0821 | 4.1966 | 0.0000 | 0.0000 | 223187.0000 | 0.8744 | 15.5363 |
| cnn_bilstm_se | deep_learning | 0.1667 | 0.0889 | 0.1667 | 0.1143 | 2.6524 | 3.0227 | -0.1185 | 4.5972 | 0.0000 | 0.0000 | 239859.0000 | 0.9393 | 15.4717 |
| full_cnn_bilstm_se_multitask | deep_learning | 0.1667 | 0.0667 | 0.1667 | 0.0952 | 2.6325 | 3.0299 | -0.1239 | 4.5468 | 0.0000 | 0.0000 | 256757.0000 | 1.0071 | 16.6064 |

![Overview Chart](../figures/model_comparison_overview.png)

## 2. Six-Class Confusion Matrices & Predicted vs. Actual Distance

![Confusion Matrices Grid](../figures/confusion_matrices_grid.png)

![Prediction vs Actual Distance](../figures/prediction_vs_actual_distance.png)

## 3. Fault Localization Error by Distance Range

| model_name | range_label | min_km | max_km | num_faulted_samples | mae_km | rmse_km | median_abs_error_km | max_error_km | r2_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rf_baseline | 0.0-2.0 km | 0.0000 | 2.0000 | 2 | 2.7613 | 2.9029 | 2.7613 | 3.6568 | -11.2398 |
| rf_baseline | 2.0-4.0 km | 2.0000 | 4.0000 | 0 | N/A | N/A | N/A | N/A | N/A |
| rf_baseline | 4.0-6.0 km | 4.0000 | 6.0000 | 2 | 0.2542 | 0.3286 | 0.2542 | 0.4625 | -0.5975 |
| rf_baseline | 6.0-8.0 km | 6.0000 | 8.0000 | 4 | 2.3856 | 2.7653 | 2.6912 | 3.9857 | -58.1074 |
| rf_baseline | 8.0-10.0 km | 8.0000 | 10.0000 | 2 | 3.3017 | 3.3045 | 3.3017 | 3.4369 | -1019.5889 |
| svm_baseline | 0.0-2.0 km | 0.0000 | 2.0000 | 2 | 2.7613 | 2.9029 | 2.7613 | 3.6568 | -11.2398 |
| svm_baseline | 2.0-4.0 km | 2.0000 | 4.0000 | 0 | N/A | N/A | N/A | N/A | N/A |
| svm_baseline | 4.0-6.0 km | 4.0000 | 6.0000 | 2 | 0.2542 | 0.3286 | 0.2542 | 0.4625 | -0.5975 |
| svm_baseline | 6.0-8.0 km | 6.0000 | 8.0000 | 4 | 2.3856 | 2.7653 | 2.6912 | 3.9857 | -58.1074 |
| svm_baseline | 8.0-10.0 km | 8.0000 | 10.0000 | 2 | 3.3017 | 3.3045 | 3.3017 | 3.4369 | -1019.5889 |
| rf_svm_ensemble_baseline | 0.0-2.0 km | 0.0000 | 2.0000 | 2 | 2.7613 | 2.9029 | 2.7613 | 3.6568 | -11.2398 |
| rf_svm_ensemble_baseline | 2.0-4.0 km | 2.0000 | 4.0000 | 0 | N/A | N/A | N/A | N/A | N/A |
| rf_svm_ensemble_baseline | 4.0-6.0 km | 4.0000 | 6.0000 | 2 | 0.2542 | 0.3286 | 0.2542 | 0.4625 | -0.5975 |
| rf_svm_ensemble_baseline | 6.0-8.0 km | 6.0000 | 8.0000 | 4 | 2.3856 | 2.7653 | 2.6912 | 3.9857 | -58.1074 |
| rf_svm_ensemble_baseline | 8.0-10.0 km | 8.0000 | 10.0000 | 2 | 3.3017 | 3.3045 | 3.3017 | 3.4369 | -1019.5889 |
| 1d_cnn | 0.0-2.0 km | 0.0000 | 2.0000 | 2 | 3.2491 | 3.3944 | 3.2491 | 4.2316 | -15.7355 |
| 1d_cnn | 2.0-4.0 km | 2.0000 | 4.0000 | 0 | N/A | N/A | N/A | N/A | N/A |
| 1d_cnn | 4.0-6.0 km | 4.0000 | 6.0000 | 2 | 0.4051 | 0.4911 | 0.4051 | 0.6827 | -2.5674 |
| 1d_cnn | 6.0-8.0 km | 6.0000 | 8.0000 | 4 | 2.6750 | 2.7032 | 2.7295 | 3.1192 | -55.4814 |
| 1d_cnn | 8.0-10.0 km | 8.0000 | 10.0000 | 2 | 3.9981 | 3.9985 | 3.9981 | 4.0507 | -1493.2705 |
| bilstm_only | 0.0-2.0 km | 0.0000 | 2.0000 | 2 | 3.7736 | 3.8647 | 3.7736 | 4.6074 | -20.6938 |
| bilstm_only | 2.0-4.0 km | 2.0000 | 4.0000 | 0 | N/A | N/A | N/A | N/A | N/A |
| bilstm_only | 4.0-6.0 km | 4.0000 | 6.0000 | 2 | 0.2488 | 0.2803 | 0.2488 | 0.3780 | -0.1623 |
| bilstm_only | 6.0-8.0 km | 6.0000 | 8.0000 | 4 | 2.6596 | 2.7153 | 2.6109 | 3.4236 | -55.9891 |
| bilstm_only | 8.0-10.0 km | 8.0000 | 10.0000 | 2 | 4.1743 | 4.1762 | 4.1743 | 4.2984 | -1629.0344 |
| cnn_bilstm | 0.0-2.0 km | 0.0000 | 2.0000 | 2 | 3.3085 | 3.4256 | 3.3085 | 4.1966 | -16.0447 |
| cnn_bilstm | 2.0-4.0 km | 2.0000 | 4.0000 | 0 | N/A | N/A | N/A | N/A | N/A |
| cnn_bilstm | 4.0-6.0 km | 4.0000 | 6.0000 | 2 | 0.3055 | 0.3970 | 0.3055 | 0.5591 | -1.3316 |
| cnn_bilstm | 6.0-8.0 km | 6.0000 | 8.0000 | 4 | 2.7851 | 2.8127 | 2.8034 | 3.3128 | -60.1499 |
| cnn_bilstm | 8.0-10.0 km | 8.0000 | 10.0000 | 2 | 4.0583 | 4.0599 | 4.0583 | 4.1702 | -1539.4825 |
| cnn_bilstm_se | 0.0-2.0 km | 0.0000 | 2.0000 | 2 | 3.4575 | 3.6405 | 3.4575 | 4.5972 | -18.2500 |
| cnn_bilstm_se | 2.0-4.0 km | 2.0000 | 4.0000 | 0 | N/A | N/A | N/A | N/A | N/A |
| cnn_bilstm_se | 4.0-6.0 km | 4.0000 | 6.0000 | 2 | 0.2916 | 0.3193 | 0.2916 | 0.4216 | -0.5077 |
| cnn_bilstm_se | 6.0-8.0 km | 6.0000 | 8.0000 | 4 | 2.6243 | 2.6592 | 2.6436 | 3.1609 | -53.6580 |
| cnn_bilstm_se | 8.0-10.0 km | 8.0000 | 10.0000 | 2 | 4.2642 | 4.2643 | 4.2642 | 4.2982 | -1698.5599 |
| full_cnn_bilstm_se_multitask | 0.0-2.0 km | 0.0000 | 2.0000 | 2 | 3.1174 | 3.4295 | 3.1174 | 4.5468 | -16.0837 |
| full_cnn_bilstm_se_multitask | 2.0-4.0 km | 2.0000 | 4.0000 | 0 | N/A | N/A | N/A | N/A | N/A |
| full_cnn_bilstm_se_multitask | 4.0-6.0 km | 4.0000 | 6.0000 | 2 | 0.2634 | 0.2961 | 0.2634 | 0.3985 | -0.2966 |
| full_cnn_bilstm_se_multitask | 6.0-8.0 km | 6.0000 | 8.0000 | 4 | 2.7510 | 2.8048 | 2.6624 | 3.5582 | -59.8092 |
| full_cnn_bilstm_se_multitask | 8.0-10.0 km | 8.0000 | 10.0000 | 2 | 4.2797 | 4.2799 | 4.2797 | 4.3221 | -1710.9843 |

![Distance Range Errors](../figures/distance_range_errors.png)

## 4. Ablation Experiments (CNN, Bi-LSTM, SE Attention, Auxiliary Heads)

| component_tested | baseline_variant | augmented_variant | delta_accuracy | delta_macro_f1 | delta_localization_mae_km | delta_localization_rmse_km | delta_high_r_f1 | delta_cable_health_f1 | delta_parameters | delta_single_sample_latency_ms | observed_interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNN Branch | bilstm_only | cnn_bilstm | -0.0833 | -0.0857 | -0.0547 | -0.0994 | 0.0000 | 0.0000 | 52992 | 2.2661 | Adding CNN Branch (bilstm_only -> cnn_bilstm): Macro-F1 delta -0.0857 (decreased), MAE delta -0.0547 km (improved). |
| Bi-LSTM Branch | 1d_cnn | cnn_bilstm | 0.0000 | 0.0119 | 0.0480 | 0.0623 | 0.0000 | 0.0000 | 152588 | 13.5735 | Adding Bi-LSTM Branch (1d_cnn -> cnn_bilstm): Macro-F1 delta +0.0119 (improved), MAE delta +0.0480 km (degraded). |
| Squeeze-and-Excitation Attention | cnn_bilstm | cnn_bilstm_se | 0.0000 | 0.0190 | 0.0039 | 0.0495 | 0.0000 | 0.0000 | 16672 | -0.0646 | Adding Squeeze-and-Excitation Attention (cnn_bilstm -> cnn_bilstm_se): Macro-F1 delta +0.0190 (improved), MAE delta +0.0039 km (degraded). |
| Auxiliary Multi-Task Heads | cnn_bilstm_se | full_cnn_bilstm_se_multitask | 0.0000 | -0.0190 | -0.0199 | 0.0072 | 0.0000 | 0.0000 | 16898 | 1.1347 | Adding Auxiliary Multi-Task Heads (cnn_bilstm_se -> full_cnn_bilstm_se_multitask): Macro-F1 delta -0.0190 (decreased), MAE delta -0.0199 km (improved). |

![Ablation Contributions](../figures/ablation_contributions.png)

## 5. Base Paper Comparison (~1.6 km Reference) & Definition Audit

- **Error Definition Mathematically Equivalent:** `True`
- **Dataset Identical to Base Paper:** `False`
- **Audit Note:** Metric definition equivalence verified: both report arithmetic mean absolute location error in kilometres (km) evaluated on faulted samples along a ~10.0 km cable (10 faulted / 12 total test samples). HOWEVER, dataset equivalence is False: this benchmark evaluates on project-generated Python pi-cascade waveforms ('reference_cable_60'), NOT the base paper's original dataset. Direct claims of superiority over the published paper are prohibited.

| model_name | observed_mae_km | delta_vs_1_6_km | lower_error_than_1_6_km_on_local_split | comparability_status | factual_assessment |
| --- | --- | --- | --- | --- | --- |
| rf_baseline | 2.2177 | 0.6177 | False | MATH_EQUIVALENT_DIFFERENT_DATA | Observed MAE = 2.2177 km (+0.6177 km above 1.6 km reference) on local test split; does not outperform 1.6 km reference benchmark. |
| svm_baseline | 2.2177 | 0.6177 | False | MATH_EQUIVALENT_DIFFERENT_DATA | Observed MAE = 2.2177 km (+0.6177 km above 1.6 km reference) on local test split; does not outperform 1.6 km reference benchmark. |
| rf_svm_ensemble_baseline | 2.2177 | 0.6177 | False | MATH_EQUIVALENT_DIFFERENT_DATA | Observed MAE = 2.2177 km (+0.6177 km above 1.6 km reference) on local test split; does not outperform 1.6 km reference benchmark. |
| 1d_cnn | 2.6005 | 1.0005 | False | MATH_EQUIVALENT_DIFFERENT_DATA | Observed MAE = 2.6005 km (+1.0005 km above 1.6 km reference) on local test split; does not outperform 1.6 km reference benchmark. |
| bilstm_only | 2.7032 | 1.1032 | False | MATH_EQUIVALENT_DIFFERENT_DATA | Observed MAE = 2.7032 km (+1.1032 km above 1.6 km reference) on local test split; does not outperform 1.6 km reference benchmark. |
| cnn_bilstm | 2.6485 | 1.0485 | False | MATH_EQUIVALENT_DIFFERENT_DATA | Observed MAE = 2.6485 km (+1.0485 km above 1.6 km reference) on local test split; does not outperform 1.6 km reference benchmark. |
| cnn_bilstm_se | 2.6524 | 1.0524 | False | MATH_EQUIVALENT_DIFFERENT_DATA | Observed MAE = 2.6524 km (+1.0524 km above 1.6 km reference) on local test split; does not outperform 1.6 km reference benchmark. |
| full_cnn_bilstm_se_multitask | 2.6325 | 1.0325 | False | MATH_EQUIVALENT_DIFFERENT_DATA | Observed MAE = 2.6325 km (+1.0325 km above 1.6 km reference) on local test split; does not outperform 1.6 km reference benchmark. |

## 6. Factual Empirical Observations

- Best 6-class test classification Macro-F1 observed: 'rf_baseline' (Macro-F1=0.6111, Accuracy=0.6667).
- Lowest fault localization test MAE observed: 'rf_baseline' (MAE=2.2177 km, RMSE=2.6362 km).
- Highest High-R detection test F1 observed: 'rf_baseline' (F1=1.0000, Precision=1.0000, Recall=1.0000).
- Fastest single-sample inference latency: '1d_cnn' (1.963 ms/sample).
- Adding CNN Branch (bilstm_only -> cnn_bilstm): Macro-F1 delta -0.0857 (decreased), MAE delta -0.0547 km (improved).
- Adding Bi-LSTM Branch (1d_cnn -> cnn_bilstm): Macro-F1 delta +0.0119 (improved), MAE delta +0.0480 km (degraded).
- Adding Squeeze-and-Excitation Attention (cnn_bilstm -> cnn_bilstm_se): Macro-F1 delta +0.0190 (improved), MAE delta +0.0039 km (degraded).
- Adding Auxiliary Multi-Task Heads (cnn_bilstm_se -> full_cnn_bilstm_se_multitask): Macro-F1 delta -0.0190 (decreased), MAE delta -0.0199 km (improved).
- Metric definition equivalence verified: both report arithmetic mean absolute location error in kilometres (km) evaluated on faulted samples along a ~10.0 km cable (10 faulted / 12 total test samples). HOWEVER, dataset equivalence is False: this benchmark evaluates on project-generated Python pi-cascade waveforms ('reference_cable_60'), NOT the base paper's original dataset. Direct claims of superiority over the published paper are prohibited.