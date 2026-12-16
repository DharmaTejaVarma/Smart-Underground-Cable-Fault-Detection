# Smart Underground Cable Fault Detection and Localization

**Smart Underground Cable Fault Detection and Localization Using AI-Based Synthetic Dataset Generation and Deep Learning.**

> **Project Status:** Phase 12 — Complete System Integration, Verification & Documentation (`v1.0.0`)

---

## Project Overview

This repository provides a complete end-to-end engineering platform for **three-phase underground XLPE cable fault detection, classification, localization, and high-resistance (`HIGH_R`) diagnosis**:

1. **Physics-Based & Optional MATLAB Simulation (`src/simulation/`)**: Simulates six operating regimes (`HEALTHY`, `LG`, `LL`, `LLG`, `LLL`, `HIGH_R`) emitting six-channel electrical waveforms (`Va, Vb, Vc, Ia, Ib, Ic`).
2. **Scenario Sampling & LangGraph AI Dataset Agent (`src/dataset/`, `src/agents/`)**: Parses natural-language generation requests, samples balanced/custom scenario distributions, executes simulations with retry/validation gates, and persists resumable datasets.
3. **Leakage-Free Preprocessing, Validation & Dataset Management (`src/preprocessing/`, `src/dataset/`)**: Validates signal integrity, filters/segments/optionally denoises waveforms, prevents validation/test leakage via scenario-grouped splits and train-only normalization/balancing, and exports versioned `.npy` + CSV/Parquet releases.
4. **Traditional ML Baselines & Proposed CNN–BiLSTM–SE Deep Learning (`src/models/`)**: Benchmarks Random Forest, RBF SVM, and RF distance regression alongside the four-head **1D-CNN + Bi-LSTM + Squeeze-and-Excitation (SE)** multi-task PyTorch architecture with masked distance regression.
5. **Scientific Model Comparison & Full-Stack Application (`src/evaluation/`, `src/services/`, `src/api/`, `src/ui/`)**: Runs fair ablation and distance-range studies, exports CSV/JSON/PNG/Markdown/HTML reports, manages async jobs via a thread-pool queue and SQLite, and serves a 9-page interactive Streamlit dashboard over FastAPI.

---

## System & Model Architecture

### End-to-End Platform Architecture

```text
[Streamlit 9-Page Dashboard (Plotly + Matplotlib)]
                       │ REST HTTP (src/ui/api_client.py)
                       ▼
[FastAPI Application + Middleware + Exception Handlers (src/api/)]
                       │ Dependency Injection
                       ▼
[Service Layers & Cooperative Background Job Queue (src/services/)]
   ├── GenerationService  ──► LangGraph Agent (src/agents/)
   ├── SimulationAppService ─► Python Pi-Cascade / MATLAB Adapter (src/simulation/)
   ├── DatasetAppService    ─► Loader, Validator, Splitter, Balancer, Exporter
   ├── TrainingService      ─► PyTorch MultiTaskTrainer, Optuna, TensorBoard
   ├── EvaluationService    ─► Phase 10 Comparison, Ablation & Visualization
   └── PredictionService    ─► Checkpoint Inference & SQLite Prediction Audit
                       │
        ┌──────────────┴──────────────┐
        ▼                             ▼
[SQLite ORM Metadata DB]     [File Storage (.npz, .npy, .pt, .csv, .parquet, .png)]
```

### Proposed CNN–BiLSTM–SE Multi-Task Neural Architecture

Implemented under `src/models/deep_learning/` (`256,757` default parameters):

- **Input Tensor (`(B, T, 6)` or `(B, 6, T)`):** Ordered channels `["Va", "Vb", "Vc", "Ia", "Ib", "Ic"]` (default sequence length `1024`, minimum length `8`).
- **Branch A (`cnn.py` — `CNNBranch`):** Three stacked `Conv1d -> BatchNorm1d -> ReLU -> MaxPool1d -> Dropout` blocks (default channels `(32, 64, 128)`, kernels `(7, 5, 3)`, pool `2`) + `AdaptiveAvgPool1d(1)` $\rightarrow$ `(B, 128)`.
- **Branch B (`bilstm.py` — `BiLSTMBranch`):** Layer-normalized 6-channel sequence fed into bidirectional 2-layer LSTM (`hidden_dim=64`, bidirectional output `128`) with configurable temporal pooling (`mean`, `last`, `mean_last_proj`) $\rightarrow$ `(B, 128)`.
- **Fusion & Attention (`se_attention.py`, `feature_fusion.py`):** Concatenates Branch A + Branch B into `(B, 256)`, applies `SqueezeExcitation1D` (`reduction_ratio=8`), and projects via `Linear -> LayerNorm -> ReLU -> Dropout` into shared embedding `(B, 128)`.
- **Four Separate Output Heads & Masked Multi-Task Loss (`multi_task_model.py`, `losses.py`):**
  1. **Six-Class Fault Classification** (`(B, 6)` logits, Cross-Entropy loss): `HEALTHY=0, LG=1, LL=2, LLG=3, LLL=4, HIGH_R=5`.
  2. **Continuous Fault Distance Regression** (`(B,)` in km, masked `SmoothL1Loss`/`MSELoss`/`L1Loss`): `HEALTHY` rows are masked (`distance_mask = False`), contributing exact zero loss and zero regression gradient.
  3. **Binary High-R Detection** (`(B,)` logit, `BCEWithLogitsLoss`): positive iff `fault_class == HIGH_R (5)`.
  4. **Binary Cable Health Classification** (`(B,)` logit, `BCEWithLogitsLoss`): positive iff `fault_class == HEALTHY (0)`; fault probability is `1 - sigmoid(logit)`.

---

## Technology Stack

Verified environment stack (`Python 3.11.6`):

- **Backend API & Validation:** `fastapi==0.115.6`, `uvicorn`, `pydantic==2.10.4`, `pydantic-settings`, `PyYAML`
- **Database:** SQLite via `SQLAlchemy==2.0.36`, `aiosqlite`
- **Frontend & Visualization:** `streamlit==1.30.0`, `plotly==5.18.0`, `matplotlib==3.10.0`, `seaborn==0.12.2`
- **Scientific & Deep Learning:** `numpy==1.26.4`, `pandas==2.3.3`, `scipy==1.17.0`, `torch==2.13.0`, `scikit-learn==1.4.1.post1`, `tensorboard==2.15.2`, `optuna==5.1.0`
- **Agent Orchestration & Testing:** `langgraph==1.2.10`, `pytest==9.0.3`, `httpx`, `requests`

---

## Folder Structure

```text
Smart Underground Cable Fault Detection/
├── .env.example                       # Environment override template
├── config.yaml                        # Cable, simulation, dataset, model, DB & logging settings
├── pyproject.toml                     # Package & tooling metadata
├── pytest.ini                         # Pytest markers & discovery settings
├── requirements.txt                   # Project Python dependencies
├── README.md                          # Complete documentation & runbook
├── database/
│   └── cable_fault.db                 # SQLite metadata database
├── data/
│   ├── raw/                           # Raw input waveforms
│   ├── synthetic/                     # Generated scenarios & agent synthetic datasets
│   ├── processed/                     # Preprocessed datasets & versioned releases
│   └── artifacts/                     # Simulation configs/NPZ, job queue state, checkpoints
├── experiments/
│   └── results/                       # Saved baseline, DL training & Phase 10 comparison reports
├── logs/                              # Rotating application log files
├── src/
│   ├── core/                          # config.py, logging.py, exceptions.py
│   ├── db/                            # base.py, models.py, schemas.py, repositories.py, session.py, init_db.py
│   ├── simulation/                    # base.py, python_adapter.py, matlab_adapter.py, runner.py, validator.py
│   ├── dataset/                       # labeling.py, parameter_sampler.py, scenario_builder.py, batch_generator.py,
│   │                                  # dataset_schema.py, validator.py, loader.py, splitter.py, balancer.py, exporter.py, statistics.py
│   ├── preprocessing/                 # filtering.py, segmentation.py, wavelet_denoising.py, normalization.py, pipeline.py
│   ├── agents/                        # state.py, request_parser.py, planner.py, scenario_generator.py,
│   │                                  # simulation_controller.py, validation_agent.py, dataset_manager.py, agent.py
│   ├── models/
│   │   ├── baseline/                  # features.py, random_forest.py, svm.py, rf_regressor.py, evaluation.py, pipeline.py
│   │   └── deep_learning/             # _tensor_utils.py, cnn.py, bilstm.py, se_attention.py, feature_fusion.py,
│   │                                  # losses.py, multi_task_model.py, train.py, evaluate.py, predict.py
│   ├── evaluation/                    # comparison.py, ablation.py, distance_analysis.py, paper_comparison.py, visualization.py
│   ├── services/                      # job_queue.py, generation_service.py, simulation_app_service.py,
│   │                                  # dataset_app_service.py, training_service.py, evaluation_service.py, prediction_service.py
│   ├── api/                           # dependencies.py, main.py, routes/{health,cables,simulation,scenarios,agent,generation,preprocessing,dataset,baselines,deep_learning,training,evaluation,prediction}.py
│   └── ui/                            # api_client.py, views.py, app.py
└── tests/                             # Unit, smoke & end-to-end integration tests across Phases 1–12
```

---

## Installation Steps

1. **Prerequisites:** Python `3.11` (64-bit) and `pip`.
2. **Create and activate a virtual environment:**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(Linux/macOS: `python3.11 -m venv .venv && source .venv/bin/activate`)*

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Initialize environment & SQLite database:**

   ```powershell
   Copy-Item .env.example .env
   python -m src.db.init_db
   ```

---

## Configuration Instructions

Runtime settings load cleanly from [config.yaml](file:///D:/Final_year_projects/Smart%20Underground%20Cable%20Fault%20Detection/config.yaml) and override via `.env` / environment variables (`src/core/config.py`):

- **`cable:`** Reference 11 kV, 50 Hz, 10.0 km XLPE 240 mm² copper cable (`R=0.32 ohm/km`, `L=0.38 mH/km`, `C=0.21 uF/km`, `G=1.0e-6 S/km`, `soil_resistivity=100 ohm·m`, `burial_depth=1.2 m`).
- **`simulation:`** `adapter: "auto"`, `sampling_rate_hz: 50000.0`, `duration_sec: 0.2`, `pre_fault_duration_sec: 0.04`, `num_pi_sections: 20`, fault distance `[0.1, 9.9]` km, fault resistance `[0.1, 100.0]` ohm (`[100.0, 1000.0]` ohm for `HIGH_R`), inception angle `[0, 360]` deg.
- **`dataset:`** Directory roots (`data/raw`, `data/synthetic`, `data/processed`, `data/artifacts`), split ratios (`0.70 / 0.15 / 0.15`), windowing (`1024`, stride `256`), and balancing/variation tolerances.
- **`model:`** Architecture (`multitask_1d_cnn_bilstm_se`), `device: "auto"` (uses CUDA when available, else CPU), branch dims (`cnn_channels`, `cnn_kernel_sizes`, `bilstm_hidden_dim`, `bilstm_num_layers`, `se_reduction_ratio`, `fusion_dim`), loss weights, and training parameters (`batch_size`, `epochs`, `learning_rate`, `early_stopping_patience`).
- **Environment Overrides (`.env`):** `APP_ENV`, `APP_DEBUG`, `DATABASE_URL`, `LOG_LEVEL`, `API_HOST`, `API_PORT`, `API_BASE_URL`, `TORCH_DEVICE`.

---

## Simulation Setup, Assumptions & Limitations

### Backends

- **Python Physics Engine (`src/simulation/python_adapter.py`):** Always available; solves coupled three-phase lumped pi-sections using Critical Damping Adjustment + Trapezoidal integration with analytical AC phasor pre-fault initialization.
- **MATLAB/Simulink Adapter (`src/simulation/matlab_adapter.py`):** Optional integration used automatically (`adapter="auto"` or `"matlab"`) only when `matlab.engine` and a configured `.slx` model path are present; otherwise reports clear unavailability (`503 SERVICE_UNAVAILABLE` if forced).

### Documented Physical Simulation Assumptions (`PYTHON_ASSUMPTIONS`)

1. The underground cable is discretized into coupled lumped-parameter pi-sections (`num_pi_sections=20`) with exact node placement at `fault_location_km`.
2. Per-unit-length `R, L, C, G` values are constant at 50 Hz (no skin-effect or frequency-dependent modal dispersion).
3. Zero-sequence coupling uses constant sequence scaling factors (`zero_sequence_factor_r=2.5`, `_l=2.5`, `_c=0.6`) rather than Carson's earth-return equations.
4. Sending end is a balanced stiff 50 Hz Thevenin source (`Rs`, `Ls`); receiving end is a balanced passive three-phase RL load.
5. Pre-fault steady state is initialized analytically; switching transients use Critical Damping Adjustment (Backward Euler half-steps) plus Trapezoidal integration.
6. `HIGH_R` faults optionally model deterministic voltage-dependent soil/arc conductance modulation without injecting arbitrary random noise as electrical waveforms.

---

## Dataset Structure, Labels & Generation Instructions

### Schema & Label Convention

- **Waveform Arrays:** NumPy `float32` / `float64` arrays of shape `(N, T, 6)` with channels ordered `(Va, Vb, Vc, Ia, Ib, Ic)` at `50 kHz` (raw simulation duration `0.2 s` = `10,000` samples; preprocessed windows `T = 1024`).
- **Six-Class Label Index (`src/dataset/labeling.py`):**
  - `0` — `HEALTHY` (`fault_location_km = null / NaN`, `fault_resistance_ohm = null / NaN`)
  - `1` — `LG` (Single line-to-ground fault)
  - `2` — `LL` (Line-to-line fault)
  - `3` — `LLG` (Double line-to-ground fault)
  - `4` — `LLL` (Three-phase symmetrical fault)
  - `5` — `HIGH_R` (High-resistance fault, e.g. `100–1000 ohm`)
- **Anti-Leakage Split & Balancing Guarantee:** Splits are grouped by scenario/parameter cluster, training-only balancing (`oversample` / `undersample` / `hybrid_target`) never touches `val` or `test`, and channel standardization (`ChannelStandardizer`) fits statistics exclusively on `train`.

### Generating Datasets via AI Agent or API

Submit a natural-language prompt via `POST /api/v1/generation/jobs` (or the Streamlit **AI Dataset Generation** page):

```python
from src.agents import DatasetGenerationAgent

agent = DatasetGenerationAgent()
output = agent.run(
    "Generate 120 underground cable fault samples with LG, LL, LLG, LLL, High-R and Healthy classes. "
    "Include different distances, resistance values and loading conditions."
)
```

---

## Model Training & Evaluation Instructions

- **ML Baselines (`src/models/baseline/pipeline.py`):** Train Random Forest classifier, scaled RBF SVM classifier, and RF distance regressor via `BaselineBenchmarkRunner` or `POST /api/v1/baselines/run`.
- **CNN–BiLSTM–SE Deep Learning (`src/models/deep_learning/train.py`):** Train via `MultiTaskTrainer` or `POST /api/v1/training/start` with `AdamW`, learning-rate scheduling (`reduce_on_plateau`, `cosine`, `step`), early stopping, best `.pt` checkpointing, TensorBoard event logging (`experiments/results/<name>/tensorboard/`), and optional Optuna tuning (`OptunaHyperparameterTuner` strictly isolated to `train + val`, leaving `test` untouched).
- **Phase 10 Scientific Comparison (`src/evaluation/comparison.py`):** Compare `rf_baseline`, `svm_baseline`, `rf_svm_ensemble_baseline`, `1d_cnn`, `bilstm_only`, `cnn_bilstm`, `cnn_bilstm_se`, and `full_cnn_bilstm_se_multitask` on identical splits via `ModelComparisonRunner` or `POST /api/v1/evaluation/compare`. Outputs save under `experiments/results/<name>/` in CSV, JSON, PNG, Markdown, and HTML.

---

## Application Startup Instructions

*(Use `python -m ...` so `uvicorn` and `streamlit` run even if user Python `Scripts\` is not on `PATH`.)*

### Option A: Single Command (Starts Both Backend & Frontend)

```bash
python run.py
```

*(Equivalent module invocation: `python -m src.run`. Starts FastAPI first, waits for `/health/ready`, then starts Streamlit on `http://localhost:8501`. Press `Ctrl+C` to stop both servers cleanly.)*

### Option B: Two Separate Terminals

#### 1. Start the FastAPI Backend

```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

#### 2. Start the Streamlit Dashboard (in a second terminal)

```powershell
python -m streamlit run src/ui/app.py --server.port 8501
```

Dashboard URL: `http://localhost:8501` — 9 integrated views:
1. **Dashboard**
2. **AI Dataset Generation**
3. **Simulation Configuration**
4. **Dataset Explorer**
5. **Dataset Validation**
6. **Model Training**
7. **Model Evaluation**
8. **Fault Prediction**
9. **Reports**

---

## API Documentation

Interactive OpenAPI / Swagger UI is served at `http://127.0.0.1:8000/docs`:

- **Health & System:** `GET /health`, `GET /health/ready`, `GET /api/v1/system/info`, `GET /api/v1/system/config`, `GET|POST|PATCH|DELETE /api/v1/cables`
- **Generation Jobs (Async/Sync):** `POST /api/v1/generation/jobs`, `GET /api/v1/generation/jobs`, `GET /api/v1/generation/jobs/{job_id}`, `GET /api/v1/generation/jobs/{job_id}/report`, `POST /api/v1/generation/jobs/{job_id}/cancel`, `POST /api/v1/generation/jobs/{job_id}/resume`
- **Simulation:** `GET /api/v1/simulation/backends`, `POST /api/v1/simulation/run`, `POST /api/v1/simulation/submit`, `GET /api/v1/simulation/runs`, `GET /api/v1/simulation/{simulation_id}/status`, `GET /api/v1/simulation/{simulation_id}/results`
- **Dataset & Validation:** `GET /api/v1/datasets`, `GET /api/v1/datasets/{id}`, `GET /api/v1/datasets/{id}/statistics`, `POST /api/v1/datasets/{id}/validate`, `POST /api/v1/datasets/export`, `POST /api/v1/datasets/manage`, `POST /api/v1/preprocessing/run`
- **Training & Checkpoints:** `POST /api/v1/training/start`, `GET /api/v1/training/jobs`, `GET /api/v1/training/jobs/{job_id}`, `POST /api/v1/training/jobs/{job_id}/cancel`, `GET /api/v1/training/jobs/{id_or_name}/history`, `GET /api/v1/training/checkpoints`
- **Evaluation & Reports:** `GET /api/v1/model/architecture`, `POST /api/v1/baselines/run`, `POST /api/v1/evaluation/compare`, `GET /api/v1/evaluation/experiments`, `GET /api/v1/evaluation/metrics/{name}`, `GET /api/v1/evaluation/reports`, `GET /api/v1/evaluation/reports/{name}`, `GET /api/v1/evaluation/confusion-matrices/{name}`, `GET /api/v1/evaluation/figures/{name}/{figure}`
- **Prediction:** `POST /api/v1/prediction/predict`, `GET /api/v1/prediction/history`

---

## Known Limitations

1. **Simplified Lumped Pi-Cascade Model:** The Python simulator is a lumped-element transient solver (`num_pi_sections=20`) and is not equivalent to a distributed-parameter electromagnetic transient solver (`Simscape`, `EMTP-RV`, or `PSCAD`). It omits Carson earth-return frequency dispersion, sheath cross-bonding transients, CT/VT saturation, and stochastic arc plasma.
2. **MATLAB Engine Unavailable in Current Runtime:** The MATLAB/Simulink adapter is implemented behind `BaseSimulationEngine` and tested with mocks/unavailability checks, but cannot execute live `.slx` runs unless MATLAB and `matlab.engine` are installed locally.
3. **Reference Benchmark Dataset Scale & Convergence:** On the workspace's 60-sample smoke release (`reference_cable_60`: `train=36 / val=12 / test=12`), random-forest baseline (`rf_baseline`: Accuracy `0.6667`, Macro-F1 `0.6111`, MAE `2.2177 km`) outperformed the 20-epoch neural architectures (`full_cnn_bilstm_se_multitask`: Accuracy `0.1667`, MAE `2.6325 km`), and **none of the tested models beat the ~1.6 km reference value** on that tiny 36-sample training set. Large multi-thousand-sample generation runs (`config.yaml` default `12000`) are required for deep model convergence.
4. **Non-Equivalent Datasets vs. Published Paper:** Direct accuracy/MAE comparisons against the base paper's ~1.6 km figure carry an explicit dataset-mismatch audit (`is_dataset_identical=False`).
5. **CPU Compute Environment:** The installed PyTorch build (`2.13.0+cpu`) runs on CPU (`cuda_available=False`); GPU acceleration activates automatically when running with CUDA-enabled PyTorch.
6. **TensorFlow Compatibility Warning on TensorBoard Import:** TensorBoard `SummaryWriter` logs `.tfevents` cleanly for PyTorch, though importing `tensorboard` emits non-fatal protobuf/TF stderr warnings if a partial `tensorflow`/`keras` install exists in user site-packages.

---

## Running Tests

```bash
python -m pytest
```
