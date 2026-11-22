# Track A Capstone Proposal: Surrogate Modeling of 2D Airfoil Aerodynamic Coefficients

## 1. Benchmark Paper
* **Citation:** M. Berger, S. Pellegrini, T. Senfter, and M. Pillei, "AI-driven prediction of aerodynamic coefficients using VAE-GAN and MLP models for 2D airfoils," *Results in Engineering*, vol. 29, p. 109504, 2026.
* **Link:** [https://doi.org/10.1016/j.rineng.2026.109504](https://doi.org/10.1016/j.rineng.2026.109504)
* **Venue Rank:** Q1 Journal (Scimago Journal Rank in Engineering; published in 2026, meeting the $\ge 2022$ recency requirement).
* **Code & Dataset Availability:** The paper's data and code are available upon request from the authors (and have been acquired directly for this reproduction). The underlying real airfoil geometries originate from the public UIUC Airfoil Coordinates Database (`m-selig.ae.illinois.edu/ads/coord_database.html`) and NACA 4-digit profiles via Airfoil Tools (`airfoiltools.com`).

---

## 2. Result to Reproduce
* **Target Table/Figure:** **Table 2** (UIUC-only MLP test performance) and **Table 3** (UIUC+GAN MLP test performance), alongside the out-of-distribution generalization curves for **NACA 0012 at $Re = 5 \times 10^5$** (**Figures 17 & 18**).
* **Evaluation Metrics:** Root Mean Squared Error ($\text{RMSE}$), Mean Absolute Error ($\text{MAE}$), and Coefficient of Determination ($R^2$) for Lift ($C_L$) and Drag ($C_D$) coefficients.
* **Reported Baseline Numbers:**
  * **UIUC-only MLP (Table 2):**
    * $C_L$: $\text{RMSE} = 0.17775$, $\text{MAE} = 0.02112$, $R^2 = 0.996686$
    * $C_D$: $\text{RMSE} = 0.04268$, $\text{MAE} = 0.000081$, $R^2 = 0.98989$
  * **UIUC+GAN MLP (Table 3):**
    * $C_L$: $\text{RMSE} = 0.18168$, $\text{MAE} = 0.02209$, $R^2 = 0.99655$
    * $C_D$: $\text{RMSE} = 0.04830$, $\text{MAE} = 0.00112$, $R^2 = 0.98294$
  * **NACA 0012 Generalization vs. XFOIL (Section 3.4 / Figs. 19–20):** UIUC+GAN achieves $\text{RMSE}(C_L) = 0.025$ ($R^2 = 0.998$) and $\text{RMSE}(C_D) = 0.002$ ($R^2 = 0.990$).

---

## 3. Research Question (Extension)
> *"Does replacing the baseline flat Multi-Layer Perceptron (MLP) with a 1D Convolutional Neural Network (1D-CNN) that explicitly exploits the spatial ordering of the 201 airfoil surface coordinates—or introducing geometric coordinate perturbation noise during inference—improve the out-of-distribution drag coefficient ($C_D$) $R^2$ and reduce $\text{RMSE}$ on the unseen NACA 0012 benchmark compared to the baseline values reported in Table 3 and Figure 19?"*

*(Note: As highlighted in Section 5 of the benchmark paper, $C_D$ exhibits higher variance and sensitivity to small geometric perturbations because the baseline MLP treats the 402 flattened coordinates as unstructured tabular features.)*

---

## 4. Data and Compute
* **Dataset:** Approximately 87,000 XFOIL simulation samples across ~1,900 distinct 2D airfoils (~1,600 real UIUC/NACA profiles + 300 VAE-GAN synthetic profiles), evaluated at $Re \in \{3\times 10^5, 5\times 10^5, 8\times 10^5\}$ and angles of attack $\alpha \in [-5^\circ, 15^\circ]$ in $1^\circ$ increments ($N_{\text{crit}} = 9$). Each geometry is standardized to 201 cosine-spaced $(x, y)$ coordinates via `AeroSandbox`, forming 404 total input features ($402 \text{ coordinates} + Re + \alpha$).
* **Software Stack:** Python 3.10+, PyTorch, Scikit-Learn (`StandardScaler`), NumPy, AeroSandbox, Matplotlib, and `pytest` for unit testing.
* **Compute Environment:** Fully executable on **Google Colab** (free T4 GPU / standard CPU runtime) as well as a local laptop CPU, matching the benchmark paper's lightweight training and sub-second CPU inference profile.

---

## 5. Project Plan & Fallback
* **Milestone 1 — Checkpoint (Friday, December 4, 2026):**
  * Complete data preprocessing, `StandardScaler` pipeline (fit strictly on the 72.25% training split), and PyTorch implementation of the 4-layer MLP ($404 \rightarrow 256 \rightarrow 256 \rightarrow 2$) trained with weighted MSE loss ($L = 1.0\,\text{MSE}(C_L) + 2.0\,\text{MSE}(C_D)$).
  * Reproduce Table 2, Table 3, and the NACA 0012 polar plots (Figs. 17–18) with verified `pytest` suites.
* **Milestone 2 — Final Hand-In (Friday, December 18, 2026):**
  * Implement and evaluate the 1D-CNN spatial architecture extension and geometric robustness/noise sensitivity analysis.
  * Compile the 4–6 page IEEE conference paper comparing baseline reproduction vs. extension metrics, finalize clean GitHub repository documentation, and link the completed Python skills profile in `README.md`.
* **Fallback Plan:**
  * If training the full 87,000-sample UIUC+GAN dataset or running live XFOIL batch sweeps encounters environment bottlenecks, fall back to reproducing the **UIUC-only baseline (Table 2)** and **NACA 0012 generalization (Figure 17)** on the precomputed `.npy` arrays (`airfoil_inputs.npy`, `airfoil_labels.npy`), followed by a focused architectural ablation (comparing loss weighting ratios and coordinate noise injection) on the MLP surrogate.