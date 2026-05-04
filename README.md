# Optimising Machine Learning for Non-Invasive Cervical Cancer Screening under Severe Class Imbalance

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Repository Structure](#repository-structure)
3. [Dataset](#dataset)
4. [Phase 1 — Reproduction of Dias et al. (project.ipynb)](#phase-1--reproduction-of-dias-et-al-projectipynb)
5. [Phase 2 — Class Imbalance Techniques (project2.ipynb)](#phase-2--class-imbalance-techniques-project2ipynb)
6. [Key Results](#key-results)
7. [Limitations](#limitations)
8. [Future Directions](#future-directions)
9. [Setup & Usage](#setup--usage)
10. [References](#references)

---

## Project Overview

Cervical cancer is the **fourth most common cancer among women globally**, and early detection is critical to improving survival outcomes. Current gold-standard diagnosis requires a colposcopy-guided biopsy — an invasive procedure that causes patient discomfort and carries clinical risk.

This project explores whether non-invasive, tabular patient data (age, STD history, lifestyle habits) combined with machine learning can serve as a reliable **clinical triage tool** — flagging high-risk patients who genuinely need a biopsy, while safely screening out low-risk patients.

### What this project does

This project has **two phases**:

**Phase 1 (`project.ipynb`):** Reproduces and critically evaluates the methodology of Dias et al. (2025), who applied four ML classifiers (XGBoost, SVM, Logistic Regression, MLP) to the UCI Cervical Cancer Risk Factors dataset. We validate their core finding that **XGBoost is the strongest classifier** and mathematically explain why their reported simultaneous >99% Accuracy and Precision is unrealistic given the 14.46:1 class imbalance.

**Phase 2 (`project2.ipynb`):** Extends the above by implementing the class-imbalance framework of Tyagi et al. (2026). We systematically evaluate **13 resampling/cleaning techniques** across **4 classifiers** using strict 10-fold Stratified Cross-Validation, analysing the Precision–Recall trade-off and G-Mean performance.

---

## Repository Structure

```
.
├── project.ipynb              # Phase 1 — Dias et al. reproduction
├── project2.ipynb             # Phase 2 — Tyagi et al. class imbalance study
├── README.md                  # This file
├── requirements.txt           # Python dependencies
└── results/                   # Generated on first run — not tracked in git
```

> **Note on the dataset:** The raw CSV (`cervical-cancer_csv.csv`) is **not committed** to this repository because it is publicly available. See the [Dataset](#dataset) section for download instructions.

---

## Dataset

**Name:** Cervical Cancer (Risk Factors) Dataset  
**Source:** UCI Machine Learning Repository / Kaggle  
**Download:** [https://www.kaggle.com/datasets/ranzeet013/cervical-cancer-dataset](https://www.kaggle.com/datasets/ranzeet013/cervical-cancer-dataset)

**Raw structure:** 858 patients × 36 attributes  
**After preprocessing:** 835 patients × 10 attributes (9 features + 1 target)

| Property | Value |
|---|---|
| Total patients (raw) | 858 |
| Total patients (after preprocessing) | 835 |
| Cancer-Negative (class 0) | 781 (93.5%) |
| Cancer-Positive (class 1) | 54 (6.5%) |
| Imbalance Ratio | 14.46 : 1 |

---

## Phase 1 — Reproduction of Dias et al. (`project.ipynb`)

### What the notebook does

| Step | Description |
|---|---|
| **Step 1** | Data preprocessing: replace `?` → NaN, type conversion, feature selection via Pearson correlation (top 10 of 36), median imputation for continuous features, mode imputation for binary features, drop rows with missing Biopsy label |
| **Step 2.1** | MLP — 3 hidden layers (50→100→100 neurons), 200 epochs, `class_weight='balanced'` |
| **Step 2.2** | SVM — RBF kernel, C=46.15, `class_weight='balanced'` |
| **Step 2.3** | Logistic Regression — L2 penalty, C=2.833, `class_weight='balanced'` |
| **Step 2.4** | XGBoost — 280 trees, `scale_pos_weight` recalculated per CV fold |
| **Step 3** | Final comparison tables (Table 6: all attributes; Table 7: selected features) |

### Hyperparameters (matching Dias et al.)

| Classifier | Key Hyperparameters |
|---|---|
| XGBoost | `n_estimators=280`, `max_depth=10`, `learning_rate=0.15`, `colsample_bytree=0.7`, `min_child_weight=4` |
| Logistic Regression | `C=2.833`, `penalty='l2'`, `solver='lbfgs'`, `max_iter=100` |
| SVM | `kernel='rbf'`, `C=46.15`, `gamma='scale'` |
| MLP | `hidden_layer_sizes=(50,100,100)`, `max_iter=200` |

### Reproduction results (Table 7 — 10 Selected Features)

| Classifier | Accuracy | Precision | Recall | F1-Score | Bal. Accuracy | G-Mean |
|---|---|---|---|---|---|---|
| **XGBoost** | **96.40%** | 67.93% | **95.00%** | 77.89% | **95.76%** | **95.33%** |
| Logistic Regression | 94.52% | 57.00% | 92.50% | 68.98% | 93.60% | 93.10% |
| SVM | 93.13% | 54.19% | 79.17% | 60.78% | 86.65% | 84.94% |
| MLP | 95.89% | 71.71% | 71.67% | 69.32% | 84.64% | 82.29% |

### Critical finding — why the paper's claims are unrealistic

Dias et al. claim simultaneous >99% Accuracy and Precision. We prove this is statistically unfeasible given the 14.46:1 imbalance:

- In a 30% test split (~250 samples): ~234 negatives, ~16 positives
- To achieve 95% Recall, the model must catch 15/16 cancer cases (TP = 15)
- This requires a wider decision net → ~7 false positives → Precision drops to ~68%
- **Our reproduction: 95.0% Recall, 67.93% Precision** — the true, honest performance

> In cervical cancer screening, this trade-off is **clinically correct**: a false positive triggers a follow-up biopsy (inconvenient but not fatal); a false negative means a missed cancer (potentially fatal).

---

## Phase 2 — Class Imbalance Techniques (`project2.ipynb`)

### Techniques evaluated (13 total)

| Category | Technique |
|---|---|
| Oversampling | Random Oversampling (ROS), SMOTE, ADASYN, Borderline-SMOTE |
| Undersampling | Random Undersampling (RUS) |
| Instance Filtering | Condensed Nearest Neighbour (CNN), Tomek Links |
| Hybrid | SMOTE-ENN, SMOTE-Tomek |
| Boosting | SMOTEBoost (AdaBoost + Decision Stump) |
| Proposed Framework | Outlier (Isolation Forest) + MNNC + Balanced Random Forest (Tyagi et al.) |
| Baseline | No resampling |

**Classifiers evaluated:** XGBoost, Logistic Regression, SVM, MLP (all 4 on every technique)  
**Evaluation:** 10-fold Stratified Cross-Validation  
**Imputation:** Median for continuous features (Age, STDs count); mode for all binary features  
**Primary metrics:** G-Mean, Balanced Accuracy, Recall

### Best technique per classifier (optimised for G-Mean)

| Classifier | Best Technique | G-Mean | Bal. Accuracy | Recall |
|---|---|---|---|---|
| XGBoost | ADASYN | 91.70% | 91.94% | 87.33% |
| Logistic Regression | CNN | 93.37% | 93.51% | 91.00% |
| MLP | SMOTE-ENN | 92.40% | 92.58% | 89.00% |
| SVM | Random Undersampling | 90.78% | 91.02% | 89.33% |

### Key findings

1. **Accuracy is misleading** — it hovers at 94–96% for almost all techniques because of the 14:1 imbalance. G-Mean and Balanced Accuracy are the correct metrics here.

2. **Oversampling helps non-linear models** — ADASYN and SMOTE-ENN push XGBoost and MLP G-Mean above 91%, rescuing their minority-class detection.

3. **Filtering helps linear models** — CNN paired with Logistic Regression achieves the highest single G-Mean (93.37%) by removing redundant majority points without introducing synthetic noise.

4. **MNNC+BRF underperforms on this dataset** — Tyagi's proposed framework achieves only 83.9% G-Mean and Precision collapses to ~24%, because the feature space includes clinical proxy tests (Schiller, Hinselmann, Citology) that make the classes too separable. MNNC is designed for overlap-heavy data; applying it here destroys valid majority-class geometry.

5. **Tomek Links is insufficient alone** — removing a few boundary pairs does not address a 14:1 numerical imbalance.

---

## Key Results

### Precision–Recall Trade-off

The trade-off plot maps all model evaluations. The top-right quadrant (Precision >50%, Recall >80%) is the **optimal clinical zone**:
- Baseline XGBoost already sits in this zone — confirming its structural superiority
- SMOTE-ENN moves MLP into the optimal zone (Recall 89%)
- Tyagi's MNNC+BRF achieves high Recall (~88%) but Precision collapses to ~24% — clinically unacceptable for a triage tool

### G-Mean Heatmap

The heatmap (Technique × Classifier) shows:
- **Dark green (>91%):** XGBoost+ADASYN, LR+CNN, MLP+SMOTE-ENN, SVM+RUS
- **Light/red:** Tomek Links (boundary cleaner only), MNNC+BRF (over-cleaning on separable data)

---

## Limitations

This project was conducted rigorously but with full transparency about its constraints:

1. **Feature overlap / proxy leakage:** Features like Schiller, Hinselmann, and Citology are themselves clinical tests performed after suspecting cancer. They act as near-proxies for the biopsy target, making the dataset artificially separable. A model using only demographic/behavioural features would be harder but more clinically realistic.

2. **Dataset size:** Only 835 usable patients, of whom 54 are cancer-positive. Results may not generalise to different populations.

3. **Single source:** The data comes from one hospital in Caracas, Venezuela. Population bias is a real concern.

4. **Dias et al. inconsistency:** The Dias et al. paper cites the **SIPaKMeD image dataset** in its title and abstract, yet their feature table and our reproduction both confirm they actually used the **UCI Cervical Cancer Risk Factors tabular dataset**. These are fundamentally different data modalities — SIPaKMeD consists of microscopy cell images, not patient risk factor records. To independently verify this, we conducted a separate project directly on the SIPaKMeD image dataset (see: [github.com/PalwarPankaj/project_pankaj_palwar](https://github.com/PalwarPankaj/project_pankaj_palwar)), which confirms that SIPaKMeD is purely an image-based dataset and bears no resemblance to the tabular features used by Dias et al. Consequently, their near-perfect metrics (99.67% accuracy + 95% precision + 95% recall simultaneously) are unreplicable under honest cross-validation on the actual imbalanced tabular data.

5. **No external validation:** All results are from cross-validation on the same dataset. Clinical deployment would require validation on a held-out, independent cohort.

---

## Future Directions

These directions follow directly from the project's findings and are technically feasible:

1. **Purely behavioural feature set:** Remove all clinical proxy tests (Schiller, Hinselmann, Citology, Dx:Cancer) and retrain on demographic/lifestyle features only. This tests the model's true non-invasive capability.

2. **Explainable AI (XAI):** Apply SHAP values to the best XGBoost pipeline to identify which patient features most drive cancer predictions. This is essential for clinical adoption.

3. **Cost-sensitive loss function:** Encode an asymmetric penalty directly into XGBoost's objective — penalise False Negatives far more heavily than False Positives — as an alternative to data-level resampling.

4. **Larger, multi-centre dataset:** Validate the pipeline on a larger, geographically diverse cervical cancer dataset to assess generalisation.

---

## Setup & Usage

### 1. Clone the repository

```bash
git clone https://github.com/PalwarPankaj/Optimising-Machine-Learning-for-Non-Invasive-Cervical-Cancer-Screening-under-Severe-Class-Imbalance.git
cd Optimising-Machine-Learning-for-Non-Invasive-Cervical-Cancer-Screening-under-Severe-Class-Imbalance
```

### 2. Download the dataset

Download `cervical-cancer_csv.csv` from:  
[https://www.kaggle.com/datasets/ranzeet013/cervical-cancer-dataset](https://www.kaggle.com/datasets/ranzeet013/cervical-cancer-dataset)

Place it in the **project root directory** (same folder as the notebooks). Both notebooks already read the file as `"cervical-cancer_csv.csv"` from the working directory — no path changes are needed.

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the notebooks

**Phase 1:**
```bash
jupyter notebook project.ipynb
```
Run all cells from top to bottom. This generates intermediate CSV outputs inside a `results/` folder.

**Phase 2:**
```bash
jupyter notebook project2.ipynb
```
Run all cells from top to bottom. This notebook contains its own self-contained preprocessing pipeline and does not depend on any output from Phase 1.

### Environment

Tested on Python 3.9+. All required libraries:

| Library | Purpose |
|---|---|
| `numpy >= 1.23` | Numerical operations |
| `pandas >= 1.5` | Data loading and manipulation |
| `matplotlib >= 3.6` | Plots and figures |
| `seaborn >= 0.12` | Heatmaps and scatter plots |
| `scikit-learn >= 1.3` | All classifiers, CV, metrics, imputation |
| `xgboost >= 1.7` | XGBoost classifier |
| `imbalanced-learn >= 0.11` | All resampling techniques (Phase 2) |
| `plotly >= 5.0` | Interactive Precision–Recall scatter (Phase 2) |

---

## References

1. **Dias et al. (2025)** — Cervical cancer classification from Pap smear cells using machine learning models. *Academia Oncology*, 2. https://doi.org/10.20935/AcadOnco7966

2. **Tyagi et al. (2026)** — A hybrid framework for cervical cancer detection using mutual natural neighbor cleaning to address class imbalance and overlap. *Discover Computing*, 29:99. https://doi.org/10.1007/s10791-026-09950-w

3. **Fernandes et al. (2017)** — Cervical Cancer (Risk Factors) Dataset. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/383/cervical+cancer+risk+factors

4. **Chen & Guestrin (2016)** — XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD*.

5. **Chawla et al. (2002)** — SMOTE: Synthetic Minority Over-sampling Technique. *JAIR*, 16, 321–357.

6. **He et al. (2008)** — ADASYN: Adaptive Synthetic Sampling Approach for Imbalanced Learning. *IJCNN*.

7. **Chawla et al. (2003)** — SMOTEBoost: Improving prediction of the minority class in boosting. *PKDD*.

8. **Chen, Liaw & Breiman (2004)** — Using Random Forest to learn imbalanced data. *UC Berkeley*.

---

*This project was conducted as part of the my semester project at IISER Pune. All results reported are from honest cross-validated evaluation. No training-set metrics are reported as test performance.*
