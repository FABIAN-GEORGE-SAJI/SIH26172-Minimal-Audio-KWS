# Analytical Edge-Size Recommendation: Minimal Audio Representations for Always-On Edge Listening

**Project:** SIH26172 / Group G7 — Minimal Audio Representations for Always-On Edge Listening  
**Course Context:** Unsupervised Learning Course Study  
**Document Classification:** Analytical Architecture & Representation Specification  

---

## 1. Executive Specification & Optimal Operating Point

Based on empirical sweeps across **43 distinct configurations across 5 representation families** (Front-End DSP Pruning, Linear PCA, Conv2D Bottleneck Autoencoder, Gaussian Random Projection, and Out-of-Sample UMAP), this study establishes the **optimal minimal audio representation** for 1.0-second 16 kHz audio windows:

$$\mathbf{Z}^* = \text{Family A: DSP Pruning at } (C=8, T=26) \quad (d = 208 \text{ scalar elements})$$

### Primary Performance Metrics at $(C=8, T=26)$:
- **Held-Out Test ROC-AUC:** **$0.9907$** (vs. $0.9870$ for Full MFCC Baseline)
- **Held-Out Test PR-AUC:** **$0.8910$** (vs. $0.8135$ for Full MFCC Baseline, **+7.7% absolute gain**)
- **Operational Sensitivity (TPR @ 1.0% Val-Calibrated FAR):** **$88.21\%$** (vs. $83.59\%$ for Full Baseline, **+4.6% absolute gain**)
- **Noise Robustness @ 15 dB White Noise:** **$74.87\%$ TPR** (vs. $23.08\%$ for Full Baseline, **+51.8% absolute gain**)
- **Noise Robustness @ 5 dB White Noise:** **$34.36\%$ TPR** (vs. $0.51\%$ for Full Baseline, **+33.8% absolute gain**)
- **Downstream Classifier Probe Footprint:** **7,137 parameters** ($27.88\text{ KB}$ FP32, $6.97\text{ KB}$ INT8)

---

## 2. Rigorous Byte Math & Multi-Scale Compression Ratios

For an always-on edge listening system buffering audio continuously into static RAM, representation size dictates battery life, SRAM bus contention, and memory leak vulnerability.

| Representation Format | Temporal Window | Channels $\times$ Frames | Scalar Elements ($d$) | Memory Footprint (FP32) | Memory Footprint (INT8 / PCM) | Compression vs. Full MFCC | Compression vs. Raw PCM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw 16 kHz Audio (16-bit PCM)** | 1.0 s | $1 \times 16,000$ | 16,000 | 64,000 B (62.50 KB) | **32,000 B (31.25 KB)** | $0.13\times$ | **$1.0\times$ (Reference)** |
| **Full MFCC Baseline (40x101)** | 1.0 s | $40 \times 101$ | 4,040 | 16,160 B (15.78 KB) | **4,040 B (3.95 KB)** | **$1.0\times$ (Baseline)** | **$7.92\times$** |
| Family B: PCA Latent ($d=256$) | 1.0 s | $256 \times 1$ | 256 | 1,024 B (1.00 KB) | 256 B (0.25 KB) | $15.78\times$ | $125.0\times$ |
| Family C: Conv-AE ($d=128$) | 1.0 s | $128 \times 1$ | 128 | 512 B (0.50 KB) | 128 B (0.12 KB) | $31.56\times$ | $250.0\times$ |
| **Recommended: Family A ($8 \times 26$)** | **1.0 s** | **$8 \times 26$** | **208** | **832 B (0.81 KB)** | **208 B (0.20 KB)** | **$19.42\times$** | **$153.85\times$** |
| Extreme Compact: Family A ($8 \times 13$) | 1.0 s | $8 \times 13$ | 104 | 416 B (0.41 KB) | 104 B (0.10 KB) | $38.85\times$ | $307.69\times$ |
| Sub-Collapse Floor: Family A ($4 \times 13$) | 1.0 s | $4 \times 13$ | 52 | 208 B (0.20 KB) | 52 B (0.05 KB) | $77.69\times$ | $615.38\times$ |
| Collapsed State: Family A ($4 \times 7$) | 1.0 s | $4 \times 7$ | 28 | 112 B (0.11 KB) | 28 B (0.03 KB) | $144.29\times$ | $1,142.86\times$ |

### Mathematical Reductions:
1. **Vs. Full MFCC Baseline:**
   $$\text{Compression Ratio} = \frac{4040}{208} = \mathbf{19.42\times} \quad (\mathbf{94.85\%} \text{ reduction in representation memory})$$
2. **Vs. Raw 16 kHz 16-bit PCM Audio:**
   - **Scalar Dimension Reduction:** $16,000 \rightarrow 208$ elements = **$76.92\times$ reduction**.
   - **Byte Footprint Reduction:** $32,000\text{ bytes} \rightarrow 208\text{ bytes (INT8)}$ = **$153.85\times$ reduction** (**$99.35\%$ reduction**).

---

## 3. The "Hidden Frontend Overhead" Fallacy Across Representation Families

In academic literature, latent projection methods (PCA, Autoencoders, UMAP) are often cited as producing smaller representations (e.g. $d=64$). However, on an embedded system with limited Flash/SRAM, **the memory required to compute the representation is vastly more critical than the vector size itself**.

| Representation Family | Target Dim $d$ | Frame Size (INT8) | Extra On-Device Storage Required to Extract Features | Embedded Feasibility Assessment |
| :--- | :---: | :---: | :---: | :--- |
| **Family A (DSP Pruning)** | **208** | **208 B** | **0 Bytes** (pure parameter change in FFT/DCT) | **Optimal:** Instant execution; reduces FFT compute cycles. |
| Family B (PCA Projection) | 64 | 64 B | **$1,034,240\text{ Bytes}$ ($1.01\text{ MB}$ FP32 matrix)** | **Infeasible:** Exceeds total Flash/RAM of Cortex-M4 (typically 256–512 KB). |
| Family C (Conv2D AE) | 64 | 64 B | **$1,159,296\text{ Bytes}$ ($1.13\text{ MB}$ Encoder weights)** | **Infeasible:** Heavy neural network execution merely to compute inputs. |
| Family D (Random Projection) | 64 | 64 B | **$1,034,240\text{ Bytes}$ ($1.01\text{ MB}$ Gaussian matrix)** | **Infeasible:** Same matrix overhead as PCA without data alignment. |
| Family E (Out-of-Sample UMAP) | 32 | 32 B | **$4,874,240\text{ Bytes}$ ($4.76\text{ MB}$ PCA + 15k Vertices)** | **Impossible:** Requires graph-distance lookups over 15,000 reference points. |

**Analytical Conclusion:** Front-End DSP Pruning is the **only representation family with strictly zero on-device storage overhead**.

---

## 4. Theoretical Justification: Spectral Entropy, Nyquist Cadence & Participation Ratio

### 1. Participation Ratio Theoretical Match:
In Phase 4, the exact unconstrained eigenspectrum of the 4,040-dimensional standardized audio manifold revealed an **Effective Linear Dimensionality (Participation Ratio)** of:

$$\text{PR} = \frac{\left(\sum \lambda_i\right)^2}{\sum \lambda_i^2} = \mathbf{212.33}$$

The empirical optimal elbow dimension of **$d = 208$** ($(C=8, T=26)$) corresponds **almost exactly to the mathematical Participation Ratio ($212.33$)**. Below $d \approx 212$, genuine phonetic structural variance is discarded; above $d \approx 212$, dimensions capture only orthogonal noise and speaker-specific harmonic jitter.

### 2. Frequency Truncation ($C=8$):
Speech formant frequencies essential for discriminating vowel-consonant transitions (`/m/`, `/ɑ/`, `/r/`, `/v/`, `/ɪ/`, `/n/`) reside between $100\text{ Hz}$ and $3,500\text{ Hz}$. The first 8 DCT coefficients cover these primary vocal tract resonances. Coefficients $9..40$ capture pitch harmonics, micro-glottal buzz, and high-frequency white noise. Pruning to $C=8$ acts as a structural acoustic bandpass filter.

### 3. Temporal Syllabic Nyquist Limit ($T=26$):
The word `marvin` spans approximately $600\text{ ms}$ to $800\text{ ms}$ with two distinct phonetic syllables (`mar` and `vin`). At $T=26$ frames per second, each temporal frame covers $\sim 38.5\text{ ms}$. According to speech perception physics, phoneme durations average $60–120\text{ ms}$. Thus, $38.5\text{ ms}$ frames satisfy the Nyquist sampling criterion for phonemic transitions. Below $T=13$ (e.g. $T=7 \approx 143\text{ ms}$ frame width), phoneme transitions are aliased into single frames, precipitating the catastrophic collapse cliff observed at $d=28$ and $d=14$.
