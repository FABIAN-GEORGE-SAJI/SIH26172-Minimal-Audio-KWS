# Minimal Audio Representations for Always-On Edge Listening
### SIH26172 / Group G7 — Unsupervised Learning Course Study

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI Showcase](https://img.shields.io/badge/FastAPI-1.0.0-009688.svg)](http://localhost:8000)
[![Tests Passing](https://img.shields.io/badge/Tests-7%20Passed-brightgreen.svg)](tests/test_webapp.py)

An unsupervised learning and acoustic topology study investigating the minimal mathematical representations required for always-on keyword spotting (KWS) on extreme edge microcontrollers (Cortex-M4/M7, 256–512 KB SRAM). We evaluate the structural limits of audio representations across 5 compression families (DSP Pruning, PCA/SVD, Conv2D Autoencoders, Random Projections, and UMAP) spanning 4,040 dimensions down to 2 dimensions (43 configurations across 5 families).

---

## 1. Executive Summary & Core Findings

1. **The Intrinsic Linear Dimension ($PR = 212.33$):**  
   Eigenspectrum decomposition computed strictly on the **85,130 training clips** (within the 106,247-clip corpus) reveals a global participation ratio of $PR = 212.33$ and a 50% cumulative variance knee at $d = 149$, maintaining zero data leakage across splits.
2. **The Optimal Edge Representation (Family A $8 \times 26$, $d = 208$):**  
   Matches the intrinsic participation ratio almost exactly ($d = 208 \approx 212$). It reduces memory footprint by **$19.42\times$ vs. Full MFCC** ($208\text{ B}$ vs. $4,040\text{ B}$ INT8) and **$153.85\times$ vs. Raw PCM** ($32,000\text{ B}$), while **exceeding** the full baseline's test PR-AUC (**$0.8910$ vs. $0.8135$**, a **+7.75 percentage-point gain**) against the identical 7,137-parameter Family A DS-CNN probe.
3. **Severe Noise Robustness Advantage:**  
   Under 15 dB SNR acoustic noise stress, the compact $8 \times 26$ representation preserves **$74.87\%$ TPR** at 1.0% FAR, whereas the unpruned full MFCC collapses to **$23.08\%$ TPR** (a **$51.79$ percentage-point advantage** for the minimal representation due to high-frequency/boundary noise rejection).
4. **Catastrophic Topology Collapse ($d < 52$):**  
   Below $d = 52$, neighbourhood trustworthiness and classification performance degrade catastrophically ($4 \times 7, d=28 \rightarrow 0.6014\text{ PR-AUC}$; $2 \times 7, d=14 \rightarrow 0.4433\text{ PR-AUC}$).
5. **Zero Data or Speaker Leakage:**  
   Strict speaker disjointness is enforced across all 106,247 clips ($0$ speaker overlap across $2,112$ train, $256$ validation, and $250$ test speakers). All feature scalers and latent projections are fitted strictly on the training partition.

### Key Benchmark Metrics

| Representation Format | Shape ($C \times T$) | Scalar Dims ($d$) | Memory (INT8) | Compression vs. MFCC | Compression vs. Raw PCM | Test PR-AUC | Test TPR @ 1% FAR (Val-Calib) | Test TPR @ 15 dB SNR | Extra Front-End Memory |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw 16 kHz Audio (16-bit PCM)** | $1 \times 16,000$ | 16,000 | 32,000 B | $0.13\times$ | $1.0\times$ (Ref) | — | — | — | 0 B |
| **Full MFCC Baseline** | $40 \times 101$ | 4,040 | 4,040 B | $1.00\times$ (Base) | $7.92\times$ | 0.8135 | 83.59% | 23.08% | 0 B |
| **Mid-Scale (Family A)** | $10 \times 51$ | 510 | 510 B | $7.92\times$ | $62.75\times$ | 0.8814 | 87.69% | 74.87% | 0 B |
| **Recommended Elbow (Family A)** | **$8 \times 26$** | **208** | **208 B** | **$19.42\times$** | **$153.85\times$** | **0.8910** | **88.21%** | **74.87%** | **0 B** |
| Extreme DSP Pruning (Family A) | $8 \times 13$ | 104 | 104 B | $38.85\times$ | $307.69\times$ | 0.8552 | 81.54% | — | 0 B |
| Collapse Cliff (Family A) | $4 \times 7$ | 28 | 28 B | $144.29\times$ | $1,142.86\times$ | 0.6014 | 62.05% | 7.69% | 0 B |
| Collapsed State (Family A) | $2 \times 7$ | 14 | 14 B | $288.57\times$ | $2,285.71\times$ | 0.4433 | 47.18% | — | 0 B |
| Family B: Linear PCA | $64 \times 1$ | 64 | 64 B | $63.12\times$ | $500.00\times$ | 0.5056 | 54.36% | — | 1,010 KB (FP32 Matrix) |
| Family C: Conv2D Autoencoder | $128 \times 1$ | 128 | 128 B | $31.56\times$ | $250.00\times$ | 0.7666 | 75.90% | — | 2,172 KB (FP32 Encoder) |

---

## 2. Key Empirical Visualizations

### Structure vs. Size Pareto Frontier
The empirical Pareto frontier of Test PR-AUC and Val TPR @ 1.0% FAR across all 5 representation families. Family A ($8 \times 26$, green star) delivers the global optimum:

![Structure vs. Size Curve](reports/figures/02_structure_vs_size_curve.png)

### Acoustic Noise Collapse Shift
Under calibrated Gaussian white noise stress ($15\text{ dB}, 5\text{ dB}, 0\text{ dB}$ SNR), the compact $8 \times 26$ representation out-survives the full MFCC baseline by filtering out high-frequency noise variance:

![Noise Stress Shift](reports/figures/03_snr_collapse_shift.png)

### Unsupervised Topology vs. Discriminative Performance
Neighbourhood preservation metrics (Trustworthiness $k=15$ and Continuity $k=15$) closely track the non-linear collapse cliff at $d < 52$:

![Topology vs Discrimination](reports/figures/05_unsupervised_topology_vs_discrimination.png)

---

## 3. Quick Start: Interactive Web Showcase

The repository includes a self-contained, publication-grade **FastAPI + Static Web App** with offline Plotly bundles and real PyTorch inference engine probes.

### Setup & Run Locally

```bash
# 1. Clone repository
git clone https://github.com/FABIAN-GEORGE-SAJI/SIH26172-Minimal-Audio-KWS.git
cd SIH26172-Minimal-Audio-KWS

# 2. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.lock

# 4. Launch the showcase server
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open your browser to: **[http://localhost:8000](http://localhost:8000)**

### Interactive App Tabs:
- **Tab 1: Structure vs. Size:** Interactive Pareto curve explorer with dynamic metric switching and family filters.
- **Tab 2: Manifold Collapse:** 3,000-clip scatter plot with PCA 2D and UMAP 2D projections, ground-truth overlays, and unsupervised K-Means ($K=2, 10$) clustering.
- **Tab 3: Live Audio Tester:** Pre-selected held-out clips, live microphone recording, calibrated white-noise SNR mixing ($15\text{ dB}, 5\text{ dB}, 0\text{ dB}$), and real-time 4-model evaluation.
- **Tab 4: Edge Spec & Audit:** Front-end SRAM memory overhead comparisons, participation ratio eigenspectrum decay, and leakage audit proofs.

### Run Verification Test Suite

```bash
PYTHONPATH=. pytest tests/test_webapp.py -v
```
All 7 integration tests verify static assets, offline Plotly bundles, REST APIs, and live 4-model predictions.

---

## 4. Reproducing Full Experiments from Scratch

To reproduce all preprocessing, sweeps, and model training from raw audio:

```bash
# 1. Build leakage-free manifest from Speech Commands v2 (106,247 clips)
python scripts/prepare_manifest.py

# 2. Extract baseline 40x101 MFCC and compute train-only standardizer
python scripts/extract_baseline_mfcc.py

# 3. Train full baseline DS-CNN probe (40x101)
python scripts/run_baseline.py

# 4. Execute representation sweeps across families
python scripts/sweep_dsp_pruning.py       # Family A (DSP Pruning)
python scripts/sweep_pca.py               # Family B (PCA / SVD)
python scripts/sweep_autoencoder.py       # Family C (Conv2D Autoencoder)
python scripts/sweep_family_d_rp.py       # Family D (Gaussian Random Projection)
python scripts/sweep_family_e_umap.py     # Family E (Unsupervised Out-of-Sample UMAP)

# 5. Run noise stress and unsupervised clustering benchmarks
python scripts/sweep_snr_stress.py        # Noise stress across Clean, 15dB, 5dB, 0dB
python scripts/run_unsupervised_clustering.py  # 88 clustering runs (K-Means & GMM)
python scripts/audit_phase3_and_intrinsic_dim.py # Eigenspectrum & Participation Ratio

# 6. Generate publication figures
python scripts/plot_phase3_curves.py
python scripts/plot_phase4_figures.py
```

The master analysis notebook is located at:  
`notebooks/02_minimal_audio_representation_study.ipynb`

---

## 5. Repository Structure

```text
SIH26172-Minimal-Audio-KWS/
├── app/                        # FastAPI showcase app
│   ├── main.py                 # REST API, lifespan loader, static mount
│   ├── inference.py            # 4-model inference engine & feature pipeline
│   └── static/                 # HTML, CSS, app.js, and offline plotly.min.js
├── data/
│   ├── raw/                    # [Ignored] Raw Speech Commands v2
│   └── processed/
│       └── mfcc_full/
│           └── scaler_full_mfcc.npz # Whitelisted: feature normalization statistics
├── models/
│   └── demo_assets/            # Whitelisted: tiny runtime assets for clone-and-run
│       ├── checkpoints/        # Pruned DS-CNN probes (40x101, 8x26, 4x7, 2x7)
│       ├── sample_clips/       # Held-out evaluation audio clips
│       ├── anchor_2d_embeddings.parquet # 3,000-clip PCA/UMAP coordinates
│       └── demo_thresholds.json # Frozen validation-calibrated thresholds
├── notebooks/                  # Executed research notebooks
│   ├── 01_full_mfcc_baseline.ipynb
│   └── 02_minimal_audio_representation_study.ipynb
├── reports/                    # Verified experiment CSVs and Markdown reports
│   ├── edge_size_recommendation.md
│   ├── phase4_all_families_results.csv
│   ├── phase4_unsupervised_clustering.csv
│   └── figures/                # Publication figures
├── scripts/                    # Full reproduction pipeline scripts
├── src/                        # Core library modules (dataset, features, metrics)
├── tests/                      # Full-stack integration test suite
├── requirements.lock           # Complete frozen dependencies
├── .gitignore                  # Lean git configuration with asset whitelisting
└── README.md                   # This documentation
```

---

## 6. Authors & Course Information

- **Fabian George Saji**
- **Hinjis Christopher**

**Course:** Unsupervised Learning  
**Project Track:** SIH26172 / Group G7 — Minimal Audio Representations for Always-On Edge Listening
