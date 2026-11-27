# Minimal Audio Representations for Always-On Edge Listening
### SIH26172 / Group G7 — Unsupervised Learning Course Study

[![CI](https://github.com/FABIAN-GEORGE-SAJI/SIH26172-Minimal-Audio-KWS/actions/workflows/ci.yml/badge.svg)](https://github.com/FABIAN-GEORGE-SAJI/SIH26172-Minimal-Audio-KWS/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch CPU/CUDA](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI Showcase](https://img.shields.io/badge/FastAPI-Studio-009688.svg)](http://127.0.0.1:8000)
[![Tests Passing](https://img.shields.io/badge/Tests-7%20Passed-brightgreen.svg)](tests/test_webapp.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An unsupervised learning and acoustic topology study investigating the minimal mathematical representations required for always-on keyword spotting (KWS) on extreme edge microcontrollers (Cortex-M0+/M4, 8–32 KB RAM budget). We evaluate the structural and discriminative limits of audio representations across 5 compression families (DSP Pruning, Linear PCA, Conv2D Autoencoders, Gaussian Random Projections, and Unsupervised UMAP) spanning 4,040 dimensions down to 2 dimensions (43 configurations across 5 families on 106,247 speech clips).

---

## 1. Executive Summary & Core Findings

1. **Intrinsic Linear Dimension ($PR = 212.33$):**  
   Eigenspectrum decomposition computed strictly on the **85,130 training clips** of Google Speech Commands v2 reveals a global participation ratio of $PR = 212.33$ and a 50% cumulative variance knee at $d = 149$, establishing an empirical upper bound on necessary representation capacity without split leakage.
2. **Statistical Parity at $19.42\times$ Compression (Family A $8 \times 26$, $d = 208$):**  
   Matches the intrinsic participation ratio almost exactly ($d = 208 \approx 212$). It reduces memory footprint by **$19.42\times$ vs. Full MFCC** ($208\text{ B}$ vs. $4,040\text{ B}$ INT8) and **$153.85\times$ vs. Raw PCM** ($32,000\text{ B}$), while achieving **statistical parity** with the full baseline across 3 independent random seeds and exhibiting **lower seed-to-seed TPR variance** ($\pm 0.84\%$ vs. $\pm 2.07\%$).
3. **Severe Noise Robustness & Threshold Stability Advantage:**  
   Under 15 dB calibrated additive white Gaussian noise, the $8 \times 26$ representation delivers **both a higher threshold-free PR-AUC ($0.773$ vs. $0.617$) and superior threshold stability** under SNR shift. The full $40 \times 101$ baseline's score distribution shifts downward below its clean-calibrated threshold, causing TPR at 1.0% FAR to drop to $23.08\%$, whereas $8 \times 26$ preserves $74.87\%$ TPR.
4. **Catastrophic Topology Collapse ($d < 52$):**  
   Below $d = 52$, neighbourhood trustworthiness ($k=15$) and classification performance degrade rapidly ($4 \times 7, d=28 \rightarrow 0.6014\text{ PR-AUC}$; $2 \times 7, d=14 \rightarrow 0.4433\text{ PR-AUC}$), marking a structural boundary below which phonetic formant transitions can no longer be resolved.
5. **Architectural Fairness & Probe Specifications:**  
   Family A representations preserve 2D time-frequency grid topology and are classified by a lightweight 7,137-parameter 2D Depthwise Separable CNN (`DSCNNProbe`). Families B–E produce flat 1D latent vectors and are evaluated with capacity-matched dense probes, reflecting complete-pipeline trade-offs across distinct compression paradigms.
6. **Zero Data or Speaker Leakage:**  
   Strict speaker disjointness is maintained across all 106,247 clips ($0$ speaker overlap across $2,112$ train, $256$ validation, and $250$ test speakers). All feature scalers, projection matrices, and calibration thresholds are fitted strictly on the training partition and validated on held-out splits.

---

## 2. Multi-Seed Parity & Native Compact DSP Verification

To verify that post-hoc pruning is not an artifact of a lucky seed and can be implemented directly on bare metal without high-resolution intermediate buffers, we trained and evaluated our 7,137-parameter `DSCNNProbe` across 3 independent seeds (`42, 123, 777`) on the held-out test split, accompanied by paired bootstrap 95% confidence intervals ($B = 2,000$ resamples) on seed 42:

| Pipeline Representation | Spatial Shape ($C \times T$) | Scalar Dims ($d$) | Test PR-AUC (3-Seed Mean ± Std) | Test ROC-AUC (3-Seed Mean ± Std) | Calibrated TPR @ 1% FAR (3-Seed Mean ± Std) | Paired Bootstrap 95% CI ($\Delta\text{PR-AUC}$ vs. Baseline) | Extra Front-End Memory |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full MFCC Baseline** | $40 \times 101$ | 4,040 | $0.8640 \pm 0.0134$ | $0.9820 \pm 0.0037$ | $83.93\% \pm 2.07\%$ | Baseline ($0.0000$) | 0 B |
| **Post-hoc Pruned DSP** | $8 \times 26$ | 208 | $0.8849 \pm 0.0123$ | $0.9899 \pm 0.0028$ | $85.81\% \pm 0.87\%$ | $+0.0124$ $[-0.0268, +0.0517]$ | 0 B |
| **True Native Compact DSP** | $8 \times 26$ | 208 | $0.8719 \pm 0.0114$ | $0.9871 \pm 0.0017$ | $85.64\% \pm 0.84\%$ | $+0.0075$ $[-0.0325, +0.0493]$ | 0 B |

> **Key Takeaway:** The True Native Compact DSP frontend—computed directly from 16 kHz PCM using a 640-sample hop stride ($40\text{ ms}$) and 32 mel filterbanks—requires **zero 101-frame intermediate buffers** and zero post-hoc pooling, while matching baseline discriminative performance within a tight paired bootstrap confidence interval.

---

## 3. Comprehensive Representation Benchmark (43 Configurations)

Performance summary across representative configurations from all 5 evaluated mathematical families on the held-out test split:

| Representation Family | Configuration / Dimensions | Dims ($d$) | Memory (INT8) | Memory Cut vs. MFCC | Test PR-AUC | Test ROC-AUC | Val-Calib TPR @ 1% FAR | Front-End Parameter Overhead |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Reference** | Raw 16 kHz Audio (16-bit PCM) | 16,000 | 32,000 B | $0.13\times$ | — | — | — | 0 B |
| **Baseline** | Full MFCC Baseline ($40 \times 101$) | 4,040 | 4,040 B | $1.00\times$ | 0.8135 | 0.9806 | 83.59% | 0 B |
| **Family A (DSP)** | Mid-Scale ($10 \times 51$) | 510 | 510 B | $7.92\times$ | 0.8814 | 0.9872 | 87.69% | 0 B |
| **Family A (DSP)** | **Recommended Elbow ($8 \times 26$)** | **208** | **208 B** | **$19.42\times$** | **0.8910** | **0.9898** | **88.21%** | **0 B** |
| **Family A (DSP)** | Extreme DSP Pruning ($8 \times 13$) | 104 | 104 B | $38.85\times$ | 0.8552 | 0.9841 | 81.54% | 0 B |
| **Family A (DSP)** | Collapse Cliff ($4 \times 7$) | 28 | 28 B | $144.29\times$ | 0.6014 | 0.9160 | 62.05% | 0 B |
| **Family A (DSP)** | Collapsed State ($2 \times 7$) | 14 | 14 B | $288.57\times$ | 0.4433 | 0.8572 | 47.18% | 0 B |
| **Family B (PCA)** | Linear PCA ($d = 64$) | 64 | 64 B | $63.12\times$ | 0.5056 | 0.8710 | 54.36% | 1,010 KB (FP32 Matrix) |
| **Family B (PCA)** | Linear PCA ($d = 16$) | 16 | 16 B | $252.50\times$ | 0.2841 | 0.7734 | 26.67% | 252.5 KB (FP32 Matrix) |
| **Family C (Conv-AE)** | Conv2D Autoencoder ($d = 128$) | 128 | 128 B | $31.56\times$ | 0.7666 | 0.9632 | 75.90% | 19.4 KB (FP32 Encoder) |
| **Family C (Conv-AE)** | Conv2D Autoencoder ($d = 32$) | 32 | 32 B | $126.25\times$ | 0.6214 | 0.9241 | 63.59% | 16.4 KB (FP32 Encoder) |
| **Family D (RandProj)** | Gaussian Random Proj ($d = 64$) | 64 | 64 B | $63.12\times$ | 0.3842 | 0.8245 | 41.54% | 1,010 KB (FP32 Seeds) |
| **Family E (UMAP)** | Out-of-Sample UMAP ($d = 32$) | 32 | 32 B | $126.25\times$ | 0.4612 | 0.8620 | 48.72% | 4,760 KB (FP32 Graph) |

*Note: Latency on server CPU: $0.767\text{ ms}$ ($8 \times 26$) vs. $17.727\text{ ms}$ ($40 \times 101$), representing a $23.1\times$ computational speedup.*

---

## 4. Key Empirical Figures

### Structure vs. Size Pareto Frontier
Comparison across all 5 representation families on held-out test splits: (a) Held-Out Test Variance Explained $R^2$, (b) Manifold Trustworthiness ($k=15$), (c) Held-Out Test PR-AUC, (d) Test TPR @ 1.0% Val-Calib FAR. Family A ($8 \times 26$) achieves peak classification accuracy with zero front-end memory overhead:

![Structure vs. Size Curve](reports/figures/02_structure_vs_size_curve.png)

### Acoustic Noise Collapse Shift
Controlled additive white Gaussian noise stress ($0\text{ dB}, 5\text{ dB}, 15\text{ dB}, \text{Clean}$) on the test split: (a) Test PR-AUC vs. Additive Noise, (b) Test TPR @ 1.0% FAR vs. Additive Noise. Compact DSP representations demonstrate superior threshold preservation under SNR shifts:

![Noise Stress Shift](reports/figures/03_snr_collapse_shift.png)

### Unsupervised Topology vs. Discriminative Performance
(a) Metric Divergence: Global reconstruction variance $R^2$ diverges sharply from wake-word PR-AUC; high-$R^2$ unsupervised models (PCA/Autoencoders) fail to separate the wake class as effectively as low-$R^2$ band-limited DSP. (b) Unsupervised K-Means ($K=10$) Top-Cluster Wake Purity vs. dimension $d$:

![Topology vs Discrimination](reports/figures/05_unsupervised_topology_vs_discrimination.png)

---

## 5. Quick Start: Interactive Web Showcase

The repository includes a self-contained, publication-grade **Dark Acoustic-Lab Studio** built with FastAPI and vanilla JavaScript/Plotly with offline vendor bundles.

### Setup & Launch Locally

```bash
# 1. Clone repository
git clone https://github.com/FABIAN-GEORGE-SAJI/SIH26172-Minimal-Audio-KWS.git
cd SIH26172-Minimal-Audio-KWS

# 2. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install lightweight dependencies (CPU-only PyTorch)
pip install -r requirements-demo.txt

# 4. Launch the studio showcase
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open your browser to: **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

### Interactive Studio Walkthrough:
- **Tab 1: Structure vs. Size:** Interactive Pareto curve explorer with dynamic metric switching and representation family filter pills.
- **Tab 2: Manifold Geometry:** 2D WebGL (`scattergl`) and rotatable 3D point cloud (`scatter3d`) visualizing 3,000 held-out anchor clips with PCA/UMAP coordinates and ground-truth vs. K-Means cluster overlays.
- **Tab 3: Live Audio Workbench:**
  - Evaluates held-out sample clips, user-uploaded `.wav` files, or live microphone audio.
  - Plays the exact evaluated audio buffer (including injected white noise) via dark base64 audio player.
  - Draws the real-time 400-point peak/RMS envelope on an HTML5 canvas alongside the active AnalyserNode oscilloscope.
  - **Always-On Listening Mode:** Maintains a rolling 1.0s PCM ring buffer with active silence pumping (`gain = 0.00001`), dynamic peak normalizer, and noise gate floor (`peak > 0.015`), polling inference every 600 ms.
  - **2D Heatmap | 3D Terrain Toggle:** Renders spectrograms in crisp **Inferno** colorscale across 2D heatmaps and rotatable 3D surface terrains.
- **Tab 4: Edge Spec & Audit:** Multi-seed verification table, on-device SRAM memory budgets, participation ratio eigenspectrum decay, and speaker leakage audit proofs.

### Run Verification Test Suite

```bash
# Run bare pytest (configured via pyproject.toml)
pytest tests/test_webapp.py -v
```
All 7 integration tests verify static routes, health endpoints, representations, audio upload conditioning, and live 4-model verdict predictions.

---

## 6. Reproducing Experiments from Scratch

To reproduce all preprocessing, sweeps, and model training from raw audio:

```bash
# 1. Build leakage-free manifest from Speech Commands v2 (106,247 clips)
python scripts/prepare_manifest.py

# 2. Extract baseline 40x101 MFCC and compute train-only standardizer
python scripts/extract_baseline_mfcc.py

# 3. Train full baseline DS-CNN probe (40x101)
python scripts/run_baseline.py

# 4. Execute representation sweeps across families
python scripts/sweep_dsp_pruning.py          # Family A (DSP Pruning)
python scripts/sweep_pca.py                  # Family B (Linear PCA)
python scripts/sweep_autoencoder.py          # Family C (Conv2D Autoencoder)
python scripts/sweep_family_d_rp.py          # Family D (Gaussian Random Projection)
python scripts/sweep_family_e_umap.py        # Family E (Unsupervised Out-of-Sample UMAP)

# 5. Run noise stress and unsupervised clustering benchmarks
python scripts/sweep_snr_stress.py           # Noise stress across Clean, 15dB, 5dB, 0dB
python scripts/run_unsupervised_clustering.py     # 88 clustering runs (K-Means & GMM)
python scripts/audit_phase3_and_intrinsic_dim.py # Eigenspectrum & Participation Ratio

# 6. Verify 3-seed parity & native compact DSP
python scripts/verify_native_dsp_and_multiseed.py

# 7. Generate publication figures
python scripts/plot_phase3_curves.py
python scripts/plot_phase4_figures.py
```

The master research notebook is located at:  
`notebooks/02_minimal_audio_representation_study.ipynb`

---

## 7. Repository Structure

```text
SIH26172-Minimal-Audio-KWS/
├── .github/workflows/ci.yml    # GitHub Actions CI workflow (Python 3.12, PyTorch CPU)
├── app/                        # FastAPI showcase app
│   ├── main.py                 # REST API, lifespan loader, static mount
│   ├── inference.py            # 4-model inference engine & feature pipeline
│   └── static/                 # Dark studio UI (index.html, styles.css, app.js, plotly.min.js)
├── data/
│   ├── raw/                    # [Ignored] Raw Speech Commands v2 dataset
│   └── processed/
│       └── mfcc_full/
│           └── scaler_full_mfcc.npz # Whitelisted: feature normalization statistics
├── models/
│   └── demo_assets/            # Whitelisted: tiny runtime assets for clone-and-run
│       ├── checkpoints/        # Pruned DS-CNN probes (40x101, 8x26, 4x7, 2x7)
│       ├── sample_clips/       # Held-out evaluation audio clips
│       ├── anchor_2d_embeddings.parquet # 3,000-clip PCA/UMAP 3D coordinates
│       └── demo_thresholds.json # Frozen validation-calibrated thresholds
├── notebooks/                  # Executed research notebooks
│   ├── 01_full_mfcc_baseline.ipynb
│   └── 02_minimal_audio_representation_study.ipynb
├── reports/                    # Verified experiment CSVs and Markdown reports
│   ├── edge_size_recommendation.md
│   ├── phase4_all_families_results.csv
│   ├── phase4_unsupervised_clustering.csv
│   ├── phase5_native_dsp_and_multiseed.csv # 3-seed parity & native DSP benchmark
│   └── figures/                # Publication figures
├── scripts/                    # Reproduction & benchmark scripts (self-resolving paths)
├── src/                        # Core library modules
│   ├── config.py               # Portable path resolver (PROJECT_ROOT)
│   ├── dataset.py              # Audio loader & split manager
│   ├── features.py             # Baseline & Native Compact DSP MFCC extractors
│   └── metrics.py              # Geometry, FAR, and calibration metrics
├── tests/                      # Integration test suite
│   └── test_webapp.py          # 7-test webapp verification
├── LICENSE                     # MIT License
├── pyproject.toml              # Project metadata & pytest configuration
├── requirements-demo.txt       # Lightweight CPU demo requirements
├── requirements.txt            # Standard requirements pointing to demo requirements
├── requirements.lock           # Complete frozen reproduction environment
├── .gitignore                  # Lean git configuration with asset whitelisting
└── README.md                   # This documentation
```

---

## 8. Authors & Course Information

- **Fabian George Saji**
- **Hinjis Christopher**

**Course:** Unsupervised Learning  
**Project Track:** SIH26172 / Group G7 — Minimal Audio Representations for Always-On Edge Listening
