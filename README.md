# Minimal Audio Representations for Always-On Edge Listening
### SIH26172 / Group G7 — Unsupervised Learning Course Study

[![CI](https://github.com/FABIAN-GEORGE-SAJI/SIH26172-Minimal-Audio-KWS/actions/workflows/ci.yml/badge.svg)](https://github.com/FABIAN-GEORGE-SAJI/SIH26172-Minimal-Audio-KWS/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch CPU/CUDA](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI Showcase](https://img.shields.io/badge/FastAPI-Studio-009688.svg)](http://127.0.0.1:8000)
[![Tests Passing](https://img.shields.io/badge/Tests-7%20Passed-brightgreen.svg)](tests/test_webapp.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An unsupervised learning and acoustic topology study investigating the minimal mathematical representations required for always-on keyword spotting (KWS) on edge microcontrollers (ARM Cortex-M4, 256–512 KB SRAM budget). We evaluate the structural and discriminative limits of audio representations across 5 compression families (DSP Pruning, Linear PCA, Conv2D Autoencoders, Gaussian Random Projections, and Unsupervised UMAP) spanning 4,040 dimensions down to 2 dimensions (43 configurations across 5 families on 106,247 speech clips).

---

## 1. Executive Summary & Core Findings

1. **Empirical Intrinsic Linear Dimension ($PR = 212.33$):**  
   Eigenspectrum decomposition computed strictly on the **85,130 training clips** of Google Speech Commands v2 reveals a global participation ratio of $PR = 212.33$ and a 50% cumulative variance knee at $d = 149$, establishing an empirical upper bound on necessary representation capacity without split leakage. The correspondence between this linear threshold and the optimal Family A representation ($d = 208$) is an empirical observation suggesting that wake-word discriminative information survives down to the corpus linear participation ratio.
2. **Comparable Performance at $19.42\times$ Compression (Family A $8 \times 26$, $d = 208$):**  
   Under a rigorous 30-epoch, 3-seed benchmark (Phase 5), the compact $8 \times 26$ representation achieves **no statistically detectable difference (comparable performance)** compared to the unpruned $40 \times 101$ baseline while reducing feature dimensions by **$19.42\times$** ($208\text{ B}$ vs. $4,040\text{ B}$ theoretical INT8) and **$153.85\times$ vs. Raw PCM** ($32,000\text{ B}$). Across $n=3$ independent seeds (`42, 123, 777`), the observed spread is PR-AUC $0.8849 \pm 0.0123$ (pruned) vs. $0.8640 \pm 0.0134$ (baseline), with observed TPR@1%FAR spread of $85.81\% \pm 0.87\%$ vs. $83.93\% \pm 2.07\%$ (population standard deviation, ddof=0).
3. **Severe Noise Robustness & Threshold Stability Advantage (Single-Seed Phase 3 Checkpoints):**  
   Under 15 dB calibrated additive white Gaussian noise on held-out test audio, the $8 \times 26$ representation demonstrates **both a higher threshold-free ranking gain (PR-AUC $0.773$ vs. $0.617$) and superior threshold stability** under clean-calibrated operating points. When noise is introduced, the full $40 \times 101$ baseline's score distribution shifts downward below its clean-calibrated threshold, causing TPR at 1.0% FAR to drop to $23.08\%$, whereas $8 \times 26$ preserves $74.87\%$ TPR. (Evaluated on single-seed Phase 3 checkpoints under additive white Gaussian noise only).
4. **Catastrophic Topology Collapse ($d < 52$):**  
   Below $d = 52$ (specifically when temporal dimension reaches $T = 7$, e.g. $4 \times 7$ at $d=28$ and $2 \times 7$ at $d=14$), neighbourhood trustworthiness ($k=15$) and classification performance degrade rapidly ($4 \times 7 \rightarrow 0.6014\text{ PR-AUC}$; $2 \times 7 \rightarrow 0.4433\text{ PR-AUC}$). We hypothesize that $T = 7$ frames ($\approx 143\text{ ms}$ pooling stride) crosses the temporal threshold below which rapid phoneme formant transitions in 1-second speech can no longer be resolved.
5. **Architectural Fairness & Probe Specifications:**  
   Family A representations preserve 2D time-frequency grid topology and are classified by a fixed 7,137-parameter 2D Depthwise Separable CNN (`DSCNNProbe`, using adaptive pooling to match varying inputs). Families B–E produce flat 1D latent vectors and are evaluated with **flat-vector probes (varying parameter counts across families)**, reflecting complete-pipeline trade-offs across distinct compression paradigms.
6. **Zero Data or Speaker Leakage:**  
   Strict speaker disjointness is maintained across all 106,247 clips ($0$ speaker overlap across $2,112$ train, $256$ validation, and $250$ test speakers). All feature scalers, projection matrices, and calibration thresholds are fitted strictly on the training partition and validated on held-out splits.

---

## 2. Primary Headline Benchmark: 3-Seed Multi-Run Parity & Native Compact DSP

To rigorously verify that compact representations achieve comparable performance to the full baseline without relying on a single lucky seed, we trained and evaluated our 7,137-parameter `DSCNNProbe` under a standardized 30-epoch protocol (lr `1e-3`, unweighted binary cross-entropy) across 3 independent random seeds (`42, 123, 777`) on the held-out test split, accompanied by paired bootstrap 95% confidence intervals ($B = 2,000$ resamples) on seed 42:

| Pipeline Representation | Spatial Shape ($C \times T$) | Scalar Dims ($d$) | Test PR-AUC (3-Seed Mean ± Std)* | Test ROC-AUC (3-Seed Mean ± Std)* | Calibrated TPR @ 1% FAR (3-Seed Mean ± Std)* | Paired Bootstrap 95% CI ($\Delta\text{PR-AUC}$ vs. Baseline)** | Extra Front-End Memory |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full MFCC Baseline** | $40 \times 101$ | 4,040 | $0.8640 \pm 0.0134$ | $0.9820 \pm 0.0037$ | $83.93\% \pm 2.07\%$ | Baseline ($0.0000$) | 0 B |
| **Post-hoc Pruned DSP** | $8 \times 26$ | 208 | $0.8849 \pm 0.0123$ | $0.9899 \pm 0.0028$ | $85.81\% \pm 0.87\%$ | $+0.0124$ $[-0.0268, +0.0517]$ | 0 B |
| **True Native Compact DSP** | $8 \times 26$ | 208 | $0.8719 \pm 0.0114$ | $0.9871 \pm 0.0017$ | $85.64\% \pm 0.84\%$ | $+0.0075$ $[-0.0325, +0.0493]$ | 0 B |

> **Methodological & Hardware Precision Notes:**
> - \*Mean ± Std reported across $n = 3$ independent seeds (`42, 123, 777`) using population standard deviation (`ddof=0`), reflecting observed spread across the sample runs.
> - \*\*Paired bootstrap 95% confidence intervals for $\Delta\text{PR-AUC}$ ($B = 2,000$ resamples) were evaluated on seed 42. Because both intervals span zero ($[-0.0268, +0.0517]$ and $[-0.0325, +0.0493]$), there is **no statistically detectable difference** between baseline and compact representations.
> - **Native DSP Frontend:** `NativeCompactMFCCExtractor` computes $8 \times 26$ MFCCs directly from 16 kHz PCM using `hop_length=640` ($40\text{ ms}$) and `win_length=400` ($25\text{ ms}$) with 32 mel filterbanks. Because the hop stride exceeds the window length, frames are non-overlapping with ~37.5% of audio samples unwindowed. It was benchmarked on clean audio only; the live interactive web demo serves the post-hoc pruned checkpoints.
> - **Front-End Memory & Constant Overhead:** DSP pruning requires **0 B of learned projection weights** (unlike PCA matrix multiplication or autoencoder forward passes). Small fixed constants—per-position standardization statistics ($2 \times 208$ floats $\approx 1.6\text{ KB}$ FP32) and fixed mel/DCT tables—are standard DSP constants. All INT8 sizes ($d$ bytes) are theoretical representations; no INT8 quantization or bare-metal MCU RAM profiling has been performed yet.
> - **Latency Attribution:** The reported $23.1\times$ latency speedup ($0.767\text{ ms}$ for $8 \times 26$ vs. $17.727\text{ ms}$ for $40 \times 101$) was measured **probe-only on server CPU** (frontend DSP extraction time is not included).

---

## 3. Comprehensive Cross-Family Screening Sweep (43 Configurations)

To map the broad representation Pareto frontier across all 5 mathematical families, a **single-seed, 10-epoch screening protocol** was executed (`pos_weight`, lr `2e-3`, seed 42). Under this shorter screening protocol, the Full MFCC baseline achieved `0.8135` PR-AUC, compared to `0.8640 ± 0.0134` under the 30-epoch Phase 5 benchmark.

The table below reports exact metrics extracted directly from `reports/phase4_all_families_results.csv` for representative configurations:

| Representation Family | Configuration / Dimensions | Shape ($C \times T$) | Dims ($d$) | Theoretical Memory (INT8) | Memory Cut vs. MFCC | Memory Cut vs. Raw PCM | Test PR-AUC | Test ROC-AUC | Val-Calib TPR @ 1% FAR | Front-End Overhead (FP32) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Reference** | Raw 16 kHz Audio (16-bit PCM) | $1 \times 16,000$ | 16,000 | 32,000 B | $0.13\times$ | $1.00\times$ (Ref) | — | — | — | 0 B |
| **Baseline** | Full MFCC Baseline ($40 \times 101$) | $40 \times 101$ | 4,040 | 4,040 B | $1.00\times$ (Base) | $7.92\times$ | 0.8135 | 0.9870 | 83.59% | 0 B |
| **Family A (DSP)** | Mid-Scale ($10 \times 51$) | $10 \times 51$ | 510 | 510 B | $7.92\times$ | $62.75\times$ | 0.8814 | 0.9888 | 87.69% | 0 B |
| **Family A (DSP)** | **Recommended Elbow ($8 \times 26$)** | **$8 \times 26$** | **208** | **208 B** | **$19.42\times$** | **$153.85\times$** | **0.8910** | **0.9907** | **88.21%** | **0 B** |
| **Family A (DSP)** | Extreme DSP Pruning ($8 \times 13$) | $8 \times 13$ | 104 | 104 B | $38.85\times$ | $307.69\times$ | 0.8552 | 0.9860 | 81.54% | 0 B |
| **Family A (DSP)** | Collapse Cliff ($4 \times 7$) | $4 \times 7$ | 28 | 28 B | $144.29\times$ | $1,142.86\times$ | 0.6014 | 0.9523 | 62.05% | 0 B |
| **Family A (DSP)** | Collapsed State ($2 \times 7$) | $2 \times 7$ | 14 | 14 B | $288.57\times$ | $2,285.71\times$ | 0.4433 | 0.9370 | 47.18% | 0 B |
| **Family B (PCA)** | Linear PCA ($d = 64$) | $64 \times 1$ | 64 | 64 B | $63.12\times$ | $500.00\times$ | 0.5056 | 0.9572 | 54.36% | 1,010 KB (1,034,240 B) |
| **Family B (PCA)** | Linear PCA ($d = 16$) | $16 \times 1$ | 16 | 16 B | $252.50\times$ | $2,000.00\times$ | 0.2420 | 0.9035 | 25.64% | 252.5 KB (258,560 B) |
| **Family C (Conv-AE)** | Conv2D Autoencoder ($d = 128$) | $128 \times 1$ | 128 | 128 B | $31.56\times$ | $250.00\times$ | 0.7666 | 0.9808 | 75.90% | 2,172 KB (2,224,512 B) |
| **Family C (Conv-AE)** | Conv2D Autoencoder ($d = 32$) | $32 \times 1$ | 32 | 32 B | $126.25\times$ | $1,000.00\times$ | 0.4213 | 0.9532 | 46.15% | 612 KB (626,688 B) |
| **Family D (RandProj)** | Gaussian Random Proj ($d = 64$) | $64 \times 1$ | 64 | 64 B | $63.12\times$ | $500.00\times$ | 0.1047 | 0.7874 | 9.74% | 1,010 KB (1,034,240 B) |
| **Family E (UMAP)** | Out-of-Sample UMAP ($d = 32$) | $32 \times 1$ | 32 | 32 B | $126.25\times$ | $1,000.00\times$ | 0.1389 | 0.8129 | 12.31% | 4,760 KB (4,874,240 B) |

*Note: All values in this table are drawn directly from `reports/phase4_all_families_results.csv` under the 10-epoch screening protocol on seed 42. Extra front-end memory represents FP32 projection matrices or encoder parameters required to map 4,040-d MFCCs into the latent representation.*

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
