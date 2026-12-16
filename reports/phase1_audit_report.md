# Phase 1 Technical Audit Report & Prioritized Improvement Plan

**Project:** Smart Underground Cable Fault Detection and Localization Using AI-Based Synthetic Dataset Generation and CNN–BiLSTM–SE Deep Learning  
**Baseline Audited:** `cnn_bilstm_se_7200` (`models/cnn_bilstm_se/best_model.pth`, `reports/evaluation_report.json`)  
**Audit Scope:** Full repository (`datasets/`, `data_generation/`, `src/preprocessing/`, `src/dataset/`, `src/models/`, `src/services/training_service.py`, `config.yaml`)

---

## 1. Executive Summary of Audit Findings

Running the existing tabular feature baselines on the **exact same `datasets/processed/` held-out test waveforms (`n=1,092`)** reveals a decisive finding:

| Model / Method (Identical `waveforms_raw.npy` Split) | 6-Class Test Acc | Macro F1 | Oracle Location MAE | `HIGH_R` F1 |
|---|---:|---:|---:|---:|
| **Random Forest (`WaveformFeatureExtractor`)** | **94.32%** | **0.9435** | **1.6311 km** (`LLL: 1.18 km`) | **0.8852** |
| **RBF SVM (`WaveformFeatureExtractor`)** | **88.19%** | **0.8809** | — | **0.7552** |
| **Existing `CNNBiLSTMSEModel` (`cnn_bilstm_se_7200`)** | **75.73%** | **0.7640** | **2.0136 km** | **0.6193** (`binary head 0.5382`) |

Because RF and SVM reach **94.32% / 88.19%** on the exact waveforms where `CNNBiLSTMSEModel` reaches only **75.73%**, the underlying physics dataset contains clear class/location signal; the deficit originates from **window segmentation failures, normalization/layer bottlenecks inside CNN–BiLSTM–SE, uncalibrated auxiliary binary heads, and an overly short 20-epoch training schedule**.

---

## 2. Detailed Root-Cause Findings (Phase 1 Checklist)

### 2.1 Labels, Metadata & Dataset Integrity (Items 1, 2, 3, 4) — Verified Clean at Source
- `datasets/raw/` contains exactly **7,200 unique waveforms** (`1,200` per class: `HEALTHY=0`, `LG=1`, `LL=2`, `LLG=3`, `LLL=4`, `HIGH_R=5`), zero `LLLG` inconsistencies, zero NaN/Inf values, shape `(10000, 6)` at `50,000 Hz` (`0.2 s`).
- Ordered channels `(Va, Vb, Vc, Ia, Ib, Ic)` (`btc` layout) match end-to-end across simulation, loader, preprocessor, and model.
- `HIGH_R` threshold policy is strictly enforced (`HIGH_R`: `100.15–996.72 Ω`; `LG/LL/LLG/LLL`: `0.10–99.86 Ω`; `HEALTHY`: `NaN`).
- Zero oversampling duplicates or cross-split sample ID overlap (`0` overlap across train/val/test).

### 2.2 Critical Preprocessing & Segmentation Defect (Root Cause A — Explains LG→HIGH_R & HIGH_R→HEALTHY Confusion)
- `FaultEventSegmenter` (`mode="auto_onset"`, `window_size_samples=1024` = `20.48 ms` @ `50 kHz`, `pre_event_samples=256`, `fallback=2000`) inspects raw unfiltered cycle differences starting immediately at `cycle_samples = 1000` with low threshold (`0.005`, single-sample trigger).
- **Measured on `datasets/raw/*/batch_0001.npz` (`n=100`/class):**
  - Actual fault inception in the physics engine occurs in samples **`[2000, 3000]`** (`0.04 s` + `0–360°` phase delay).
  - **`LG`**: `19 / 100` samples triggered prematurely on measurement noise (`min=1050`, `>500` samples before inception), extracting pure pre-fault steady state! In `datasets/processed/test`, **`42 / 182` (`23.1%`) `LG` test windows have post/pre current RMS ratio `< 1.05`**, matching `CNNBiLSTMSEModel`'s **`45 / 182` LG misclassifications as `HIGH_R`** (even with low `R_f` median `4.78 Ω`!).
  - **`HIGH_R`**: `18 / 100` missed onset and hit `fallback=2000` (`[1744:2768]`), while **`20 / 100` true `HIGH_R` faults occur AFTER sample `2768`** (`[2769..2991]`). Consequently **`142 / 180` (`78.9%`)** of processed `HIGH_R` test windows had `post/pre ratio < 1.05` — effectively pure pre-fault healthy waveforms!
  - Furthermore, `TrainingService.start_training` sets `waveform_source="raw"`, completely bypassing the filtered `waveforms_processed.npy` tensor, while `preprocessing.py` segmented raw and filtered batches separately (risking window misalignment).

### 2.3 Neural Normalization & Pooling Destruction (Root Cause B — Explains 18.6% Accuracy Gap & Distance Mean-Collapse)
- **`BiLSTMBranch` `nn.LayerNorm(6)` at every time step (`src/models/deep_learning/bilstm.py:73-75, 148`)**: Subtracts mean and divides by std across the 6 channels `[Va, Vb, Vc, Ia, Ib, Ic]` **independently at every single sample `t`**. This erases:
  1. Absolute pre-fault vs. post-fault amplitude scaling (`I_post / I_pre`) separating `HEALTHY`, `HIGH_R`, and bolted faults.
  2. Cross-phase current/voltage magnitude ratios and impedance drop proportions essential for `0–10 km` distance estimation.
- **`CNNBranch` `AdaptiveAvgPool1d(1)` (`cnn.py:95`) + `BiLSTM` 1024-step `mean` pooling (`bilstm.py:30-31, 156`)**:
  - Collapses temporal ordering (smearing pre-fault steady state with fault-inception spikes and damped reflections — losing RF's top feature `half_window_rms_ratio`).
  - Unrolls BiLSTM over `1,024` steps without striding, causing vanishing temporal gradients and slow CPU training.
- **Channel Z-Score Distortion of Symmetrical Components**: RF relies heavily on residual zero-sequence `I0 = Ia+Ib+Ic` and `V0 = Va+Vb+Vc`, plus `I_max/I_min ratio` and instantaneous power `P_inst`. Applying slightly different per-phase standard deviations (`std(Ia)=793.9`, `std(Ib)=788.2`, `std(Ic)=801.1`) prevents exact `Ia+Ib+Ic = 0` cancellation unless physics-aware symmetrical/differential channels or grouped scaling are available inside the model.

### 2.4 Fault Location Regression Collapse (Root Cause C — `MAE = 2.0136 km`)
- Test predictions from `CNNBiLSTMSEModel` collapsed to a narrow band around cable midpoint (`mean=5.12 km`, `std=1.285 km`, `min=0.83`, `max=6.73`), producing errors of `3.05 km` on `(0, 2] km` and `3.49 km` on `(8, 10] km`.
- Why: (1) `LayerNorm(6)` and global avg pooling destroyed impedance-drop & transient cues, (2) unnormalized target `[0, 10] km` with unconstrained linear head and `SmoothL1Loss(beta=1.0)` competed against CrossEntropy, and (3) `1024`-sample (`20.48 ms`) windows with clipped faults lacked stable pre- vs. post-fault phasor cycles needed for reactance/voltage-sag estimation (`(0..10]` km cable $Z_1 \approx 0.34\,\Omega/\text{km}$, tiny vs. $R_f \in [0.1, 1000]\,\Omega$).

### 2.5 Split Ratio & Multi-Task Calibration Deficits (Root Causes D, E — Phase 3, 6, 7, 8)
- **Dataset Split Ratio:** `datasets/processed/` currently uses `70% / 15% / 15%` (`5040 / 1081 / 1092`). Phase 3 requires **75% Train / 15% Validation / 10% Test** (`~5400 / 1080 / 720`) grouped by scenario/parameter cluster.
- **Unweighted Binary Heads on `1:5` Class Imbalance:** `high_r_logit` (`16.7%` positive) and `cable_health_logit` (`16.7%` positive) use unweighted `BCEWithLogitsLoss` and default `threshold = 0.50`:
  - `High-R` ROC-AUC is **`0.9104`**, yet F1 at `0.50` is only **`0.5382`** (`recall=0.4889`), with **`16.8%` (`184/1092`) contradiction** against the 6-class `HIGH_R` argmax.
  - `Cable Health` ROC-AUC is **`0.9475`**, yet `HEALTHY` recall at `0.50` is **`0.3817`** (`F1=0.5090`). Threshold calibration strictly on `val` raises `HEALTHY` F1 to **`0.6900`** even without retraining!
- **Under-training:** `cnn_bilstm_se_7200` stopped at epoch `20`, where `high_r` and `cable_health` heads had only begun converging around epochs `12–19`.

---

## 3. Prioritized Improvement Plan (Phases 2–11)

1. **Phase 2 & 3 (Dataset, Preprocessing & `75:15:10` Leakage-Free Splitting):**
   - Fix `FaultEventSegmenter` to compute noise-robust cycle-difference energy (skipping filter startup edge `cycle + 64`, requiring consecutive sample confirmation, checking multi-channel RMS ratio envelope so `HEALTHY` false triggers drop to ~`0%` and premature `LG`/`HIGH_R` noise triggers drop to ~`0%`).
   - Expand effective event capture window to **`40.96 ms` (`2048` raw samples @ `50 kHz`, `[event - 512 : event + 1536]`)** and construct aligned `2048`-sample or `1024 @ 25 kHz` (anti-alias decimated) inputs (validate empirically via RF/DL on `val` which preserves HF localization better — keep `1024` vs `2048` compatible with tests!). Notice: extracting **`window_size=2048` raw @ 50 kHz** ensures **even `fallback=2000` (`[1488:3536]`) captures `>= 545` post-fault samples (`>10.9 ms`) for EVERY inception angle up to `360°`** AND holds full pre-fault + post-fault cycles!
   - Re-generate `datasets/processed/` with **75% Train / 15% Validation / 10% Test** grouped by `parameter_cluster` (`0` overlap verified) + unified zero-phase gentle denoising (`20 kHz` lowpass keeping traveling-wave harmonics while eliminating Nyquist white noise) + train-only `ChannelStandardizer`.
2. **Phase 4–9 (Controlled CNN–BiLSTM–SE & Multi-Task Loss Improvements + Ablations):**
   - **Fix `BiLSTMBranch` normalization bug**: replace destructive timestep-wise `LayerNorm(6)` across heterogeneous `[Va,Vb,Vc,Ia,Ib,Ic]` with optional channel-group scaling or disable cross-channel `LayerNorm(6)` when `standardize_inputs=True`.
   - **Upgrade temporal preservation in `CNNBranch` & `BiLSTMBranch` (configurable, keeping backward compatibility)**:
     - Multi-segment / multi-scale pooling (pre-fault vs. onset vs. post-fault max + RMS/mean pooling instead of single `AdaptiveAvgPool1d(1)`).
     - Strided CNN sequence -> BiLSTM + residual/multi-kernel branches (`7, 5, 3` + dilated/wide kernel) and physics-preserving internal feature projections (`V0, I0, V*I` channels derived internally inside model forward from `(B, T, 6)` input — preserving exact 6-channel external interface!).
   - **Improve Distance Regression (`0–10 km`)**: normalized target (`d / L`), Huber/SmoothL1 + interval calibration, dedicated local+global impedance-aware pooling head, bounded evaluation (`[0, 10] km`), and distance-interval MAE reporting (`0-2, 2-5, 5-8, 8-10 km`).
   - **Fix Multi-Task Loss & Calibration (Phases 6, 7, 8)**: positive class weighting (`pos_weight`) or Focal/BCE calibration on `high_r` & `health` (`1:5`), balanced loss weights (`cls`, `loc`, `high_r`, `health`), cosine/plateau LR scheduling with sufficient epochs (`35–45`), and **strictly validation-tuned decision thresholds** + consistency analysis between 6-class and binary heads.
3. **Phase 9–11 (Controlled Ablation, Fair Baseline Benchmark, and Final Reports):**
   - Run all models on the **exact identical `75:15:10` held-out test set**: `Random Forest`, `SVM`, `RF Regressor`, `1D-CNN only`, `CNN+BiLSTM`, `CNN+SE`, `CNN+BiLSTM+SE (base/fixed)`, and `Complete Multi-Task CNN-BiLSTM-SE (optimized)`.
   - Generate all 12 Phase 11 artifacts (curves, confusion matrices, ROC/PR curves, predicted-vs-actual & error distributions, model comparison & ablation tables), verify predictions/UI/DB compatibility, and run full `pytest`.
