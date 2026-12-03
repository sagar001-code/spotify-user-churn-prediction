# Spotify User Churn & Subscription Retention Prediction

An end-to-end Machine Learning project and Flask analytics web application built for **B.Tech in Artificial Intelligence (Semester 3)** that predicts Spotify subscription churn risk, uncovers behavioral friction signals, and benchmarks five cost-sensitive classifiers on Kaggle's `nabihazahid/spotify-dataset-for-churn-analysis` (`spotify_churn_dataset.csv`).

---

## Problem Statement & Dataset Overview

Subscription streaming platforms face continuous revenue risk from voluntary user churn. Identifying listeners likely to cancel (`is_churned = 1`) enables targeted retention interventions (such as ad-fatigue mitigation, plan recommendations, and engagement nudges).

- **Source File:** `spotify_churn_dataset.csv`
- **Dimensions:** **8,000** user records × **12** columns (`user_id` dropped prior to modeling; **10** predictive features used)
- **Target Variable (`is_churned`):**
  - **Retained (`0`):** 5,929 users (**74.11%**)
  - **Churned (`1`):** 2,071 users (**25.89%**)
- **Feature Schema:**
  - **Categorical (4):** `gender` (`Female`, `Male`, `Other`), `country` (`AU`, `CA`, `DE`, `FR`, `IN`, `PK`, `UK`, `US`), `subscription_type` (`Family`, `Free`, `Premium`, `Student`), `device_type` (`Desktop`, `Mobile`, `Web`)
  - **Numeric (6):** `age` (16–59), `listening_time` (10–299 min/day), `songs_played_per_day` (1–99), `skip_rate` (0.00–0.60), `ads_listened_per_week` (0–49), `offline_listening` (`0` or `1`)

---

## Key EDA & Domain Findings

- **Data Quality:** **0 missing values** across all 12 columns and **0 duplicate rows**.
- **Strict Structural Rules:**
  - **Paid tiers (`Family`, `Premium`, `Student`):** `offline_listening = 1` for 100% of users and `ads_listened_per_week = 0` (`min = 0, max = 0, mean = 0.00`).
  - **Free tier (`Free`):** `offline_listening = 0` for 100% of users and `ads_listened_per_week` ranges strictly from **5 to 49** ads/week (`mean = 27.53`).
- **Cohort & Correlation Analysis:**
  - Churn rates remain relatively uniform across subscription tiers (`24.93%` Free to `27.52%` Family), devices (`25.05%` Web to `26.89%` Mobile), countries (`24.33%` IN to `27.53%` PK), and genders (`25.20%` Male to `26.29%` Female).
  - Linear Pearson correlations between individual numeric features and `is_churned` are very weak (`|r| <= 0.0161`), confirming that the synthetic dataset has low linear separability.

---

## ML Pipeline & Methodology

To guarantee zero data leakage between training and validation/test folds:

1. **Stratified Train/Test Split:** 80% train (6,400 rows) / 20% hold-out test (1,600 rows) via `train_test_split(..., stratify=y, random_state=42)`.
2. **Leakage-Free Preprocessing (`ColumnTransformer` + `Pipeline`):**
   - **Numeric branch:** `SimpleImputer(strategy="median")` → `StandardScaler()`
   - **Categorical branch:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
3. **Cross-Validation:** 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` evaluating ROC-AUC and F1 inside each fold.
4. **Class Imbalance Handling:** Because ~74.11% of users are retained, unweighted classifiers collapse toward predicting `0` for all samples. Every candidate model uses cost-sensitive weighting (`class_weight="balanced"` / `"balanced_subsample"` or `compute_sample_weight("balanced", y_train)` for `GradientBoostingClassifier`).

---

## Models Benchmarked & Evaluation

Evaluated on the stratified 20% hold-out test set (`n = 1,600`: 1,186 Retained, 414 Churned) using the executed cells in `eda_analysis.ipynb`:

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Test Recall | Test Precision | Balanced Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting (Balanced)** | 0.5061 | **0.5252** | 0.2812 | 0.3496 | 0.4589 | 0.2823 | **0.5258** |
| **Random Forest (Balanced)** | 0.5046 | 0.5209 | **0.2823** | 0.2713 | 0.2464 | **0.3018** | 0.5237 |
| **Gradient Boosting (Weighted)** | 0.4970 | 0.5021 | 0.2601 | 0.3325 | 0.4710 | 0.2569 | 0.4977 |
| **Decision Tree (Balanced)** | 0.4987 | 0.4990 | 0.2589 | **0.3531** | **0.5676** | 0.2563 | 0.4963 |
| **Logistic Regression (Balanced)** | **0.5112** | 0.4967 | 0.2536 | 0.3444 | 0.4903 | 0.2654 | 0.5082 |

- **Winning Model Confusion Matrix (`HistGradientBoosting (Balanced)`):** `TN = 703`, `FP = 483`, `FN = 224`, `TP = 190` (Accuracy `0.5581`, Recall `0.4589`, Balanced Accuracy `0.5258`).
- **Permutation Importance (Mean ROC-AUC Drop, `n_repeats=10`):** Top contributing signals are `listening_time` (`+0.01141`, 29.66%), `skip_rate` (`+0.00897`, 23.32%), `gender` (`+0.00862`, 22.39%), `songs_played_per_day` (`+0.00324`, 8.41%), and `ads_listened_per_week` (`+0.00294`, 7.64%).

---

## Project Structure

```text
spotify_retention_ai/
├── spotify_churn_dataset.csv      # Kaggle Spotify churn dataset (8,000 rows × 12 columns)
├── eda_analysis.ipynb             # Executed Jupyter Notebook (EDA, plots, 5-model benchmark, importance)
├── train_model.py                 # Standalone training & artifact export script
├── app.py                         # Flask API & dark-mode retention prediction dashboard
├── test_app.py                    # Automated pytest suite (18 tests)
├── requirements.txt               # Project dependencies
├── .gitignore                     # Git ignore rules
├── artifacts/
│   ├── churn_model.joblib         # Serialized winning Pipeline
│   └── model_metadata.json        # Benchmark metrics, feature importances, and cohort stats
├── templates/
│   └── index.html                 # Web dashboard UI
└── Spotify_Churn_Project_Report.md # Formal academic submission report
```

---

## How to Run

### 1. Create & Activate a Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate   # macOS / Linux
# .venv\Scripts\activate    # Windows
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Jupyter Notebook
```bash
jupyter notebook eda_analysis.ipynb
```
Execute all cells in order (`Kernel` → `Restart & Run All`). The notebook reads `spotify_churn_dataset.csv` directly from the project root.

### 4. (Optional) Train Artifacts, Run Tests, and Launch the Web Dashboard
```bash
python train_model.py
pytest -v
python app.py
```
Then open `http://127.0.0.1:5000` in your browser.
