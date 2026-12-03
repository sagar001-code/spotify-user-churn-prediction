# Academic Machine Learning Project Report

---

## Project Metadata

- **Project Title:** Spotify User Churn and Subscription Retention Prediction
- **Submitted By:** Sagar Yadav
- **Program / Course:** B.Tech in Artificial Intelligence (Semester 3) — Machine Learning
- **GitHub Repository Link:** [https://github.com/sagar001-code/spotify-user-churn-prediction](https://github.com/sagar001-code/spotify-user-churn-prediction)

---

## 1. Abstract & Problem Statement

### 1.1 Abstract
Customer retention is a primary growth driver for subscription-based music streaming services, where acquiring a new subscriber typically costs significantly more than retaining an existing listener. This project presents an end-to-end supervised Machine Learning workflow built to predict user churn (`is_churned`) on Spotify listener behavior and subscription metadata (`spotify_churn_dataset.csv`, 8,000 user records). The system enforces strict leakage-free preprocessing using scikit-learn's `ColumnTransformer` and `Pipeline`, addresses moderate class imbalance (74.11% retained vs. 25.89% churned) via cost-sensitive weighting (`class_weight="balanced"` and `compute_sample_weight`), and benchmarks five diverse classifiers using 5-fold `StratifiedKFold` cross-validation and hold-out test evaluation. Across all evaluated models, `HistGradientBoosting (Balanced)` achieved the strongest overall ranking and class-balanced performance (Test ROC-AUC = `0.5252`, Balanced Accuracy = `0.5258`, F1-Score = `0.3496`, Recall = `0.4589`), while `Random Forest (Balanced)` achieved the highest PR-AUC (`0.2823`). Permutation importance analysis identifies daily `listening_time`, `skip_rate`, and `gender` as the leading positive contributors to churn discrimination.

### 1.2 Problem Statement
Given a listener's demographic attributes, subscription tier, listening engagement metrics, ad exposure, and offline usage, predict the binary probability of subscription churn (`is_churned = 1` for churned, `0` for retained). Beyond classification accuracy—which can be misleading under class imbalance—the objective is to maximize churn recall and balanced discrimination so retention teams can proactively intervene with at-risk users.

---

## 2. Dataset Description & Exploratory Data Analysis (EDA)

### 2.1 Dataset Schema & Integrity
The project uses the Kaggle Spotify Churn Dataset (`nabihazahid/spotify-dataset-for-churn-analysis`, stored as `spotify_churn_dataset.csv`), comprising **8,000 rows** and **12 columns**.

- **Data Quality Verification:**
  - **Missing Values:** `0` missing entries across all 12 columns.
  - **Duplicate Rows:** `0` exact duplicate records.
  - **Identifier Removal:** `user_id` (8,000 unique integers, `1` to `8000`) is dropped prior to modeling to prevent identifier memorization, leaving **10 predictive features** (4 categorical, 6 numeric).

| Feature Name | Data Type | Unique Values | Summary / Domain Range |
| :--- | :--- | :---: | :--- |
| `gender` | Categorical (`str`) | 3 | `Female` (2,659), `Male` (2,691), `Other` (2,650) |
| `country` | Categorical (`str`) | 8 | `AU`, `CA`, `DE`, `FR`, `IN`, `PK`, `UK`, `US` |
| `subscription_type` | Categorical (`str`) | 4 | `Family` (1,908), `Free` (2,018), `Premium` (2,115), `Student` (1,959) |
| `device_type` | Categorical (`str`) | 3 | `Desktop` (2,778), `Mobile` (2,599), `Web` (2,623) |
| `age` | Numeric (`int64`) | 44 | Range: `16` – `59` (Mean: `37.66`, Median: `38.0`) |
| `listening_time` | Numeric (`int64`) | 290 | Range: `10` – `299` min/day (Mean: `154.07`, Median: `154.0`) |
| `songs_played_per_day` | Numeric (`int64`) | 99 | Range: `1` – `99` songs/day (Mean: `50.13`, Median: `50.0`) |
| `skip_rate` | Numeric (`float64`) | 61 | Range: `0.00` – `0.60` (Mean: `0.30`, Median: `0.30`) |
| `ads_listened_per_week` | Numeric (`int64`) | 46 | Range: `0` – `49` ads/week (Mean: `6.94`, Median: `0.0`) |
| `offline_listening` | Binary (`int64`) | 2 | `0` or `1` (Mean: `0.75`, Median: `1.0`) |
| `is_churned` *(Target)* | Binary (`int64`) | 2 | `0` = Retained, `1` = Churned |

### 2.2 Target Class Imbalance
Exploratory distribution checks confirm a moderate class imbalance of approximately **3:1**:
- **Retained (`is_churned = 0`):** **5,929 users (74.11%)**
- **Churned (`is_churned = 1`):** **2,071 users (25.89%)**

### 2.3 Key Domain & Structural Findings
Grouping behavioral features by `subscription_type` revealed deterministic platform business rules embedded in the dataset:

| Subscription Tier | Users | Churn Rate (%) | `offline_listening` (Min / Max / Mean) | `ads_listened_per_week` (Min / Max / Mean) |
| :--- | :---: | :---: | :---: | :---: |
| **Family** | 1,908 | 27.52% | `1 / 1 / 1.00` | `0 / 0 / 0.00` |
| **Student** | 1,959 | 26.19% | `1 / 1 / 1.00` | `0 / 0 / 0.00` |
| **Premium** | 2,115 | 25.06% | `1 / 1 / 1.00` | `0 / 0 / 0.00` |
| **Free** | 2,018 | 24.93% | `0 / 0 / 0.00` | `5 / 49 / 27.53` |

- **Paid vs. Free Tier Separation:** All paid tiers (`Family`, `Student`, `Premium`) strictly receive **0 ads/week** and **100% offline listening access** (`offline_listening = 1`). Conversely, `Free`-tier listeners strictly have **no offline access** (`offline_listening = 0`) and listen to **5 to 49 ads/week** (mean `27.53`).
- **Cohort Uniformity & Weak Linear Signal:** Churn rates vary narrowly across cohorts—from `24.33%` (`IN`) to `27.53%` (`PK`) by country, `25.05%` (`Web`) to `26.89%` (`Mobile`) by device, and `25.20%` (`Male`) to `26.29%` (`Female`) by gender. Pearson correlations with `is_churned` are near zero across all numeric variables (`skip_rate`: `+0.0161`, `offline_listening`: `+0.0128`, `songs_played_per_day`: `+0.0093`, `listening_time`: `-0.0076`, `age`: `+0.0040`, `ads_listened_per_week`: `-0.0023`), indicating minimal linear separability in the synthetic dataset.

---

## 3. Data Preprocessing & Leakage-Free Pipeline Architecture

To eliminate training-serving skew and prevent any statistical information from the validation or test sets from leaking into preprocessing parameters, all transformations are encapsulated inside a scikit-learn `Pipeline` built around a `ColumnTransformer`:

1. **Stratified Train/Test Split:**
   - The 8,000 samples are partitioned using `train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)`, yielding **6,400 training rows** and **1,600 hold-out test rows** (1,186 Retained, 414 Churned) while preserving the exact `74.11% / 25.89%` class ratio.
2. **ColumnTransformer Preprocessing:**
   - **Numeric Branch (`6` features):** `SimpleImputer(strategy="median")` followed by `StandardScaler()` (fit strictly on training folds).
   - **Categorical Branch (`4` features):** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` to handle unseen categories safely in production.
3. **Stratified Cross-Validation (`StratifiedKFold`):**
   - Each candidate pipeline is evaluated using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` with `cross_validate` scoring `roc_auc` and `f1`. Because the `ColumnTransformer` sits inside the `Pipeline`, imputation, scaling, and one-hot encoding are re-fit independently on each of the 5 training folds.

---

## 4. Handling Class Imbalance

With **74.11%** of samples belonging to the negative class (`0`), a naive unweighted classifier can achieve ~74.1% raw accuracy simply by predicting every user as retained—resulting in **0% churn recall** and zero practical utility for retention campaigns.

To counteract majority-class collapse without synthetic oversampling artifacts inside cross-validation, this project applies **cost-sensitive learning**:
- **`class_weight="balanced"`** for `LogisticRegression` (`C=0.5, max_iter=1000`), `DecisionTreeClassifier` (`max_depth=6, min_samples_leaf=25`), and `HistGradientBoostingClassifier` (`max_iter=150, learning_rate=0.05, max_depth=5, min_samples_leaf=25`).
- **`class_weight="balanced_subsample"`** for `RandomForestClassifier` (`n_estimators=250, max_depth=10, min_samples_leaf=8`).
- **`compute_sample_weight("balanced", y_train)`** passed via `classifier__sample_weight` for `GradientBoostingClassifier` (`n_estimators=150, learning_rate=0.05, max_depth=3, subsample=0.85`).

Balanced weighting scales the minority-class (`is_churned = 1`) loss penalty inversely proportional to class frequency (~2.86× weight relative to retained users), lifting hold-out churn recall to **24.64% – 56.76%** across candidate models.

---

## 5. Model Benchmarking & Evaluation Metrics

### 5.1 Multi-Model Performance Comparison
All five balanced classifiers were trained on the 6,400-row training split and evaluated on the identical 1,600-row hold-out test split in `eda_analysis.ipynb`:

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1-Score | Test Recall | Test Precision | Balanced Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting (Balanced)** | 0.5061 | **0.5252** | 0.2812 | 0.3496 | 0.4589 | 0.2823 | **0.5258** |
| **Random Forest (Balanced)** | 0.5046 | 0.5209 | **0.2823** | 0.2713 | 0.2464 | **0.3018** | 0.5237 |
| **Gradient Boosting (Weighted)** | 0.4970 | 0.5021 | 0.2601 | 0.3325 | 0.4710 | 0.2569 | 0.4977 |
| **Decision Tree (Balanced)** | 0.4987 | 0.4990 | 0.2589 | **0.3531** | **0.5676** | 0.2563 | 0.4963 |
| **Logistic Regression (Balanced)** | **0.5112** | 0.4967 | 0.2536 | 0.3444 | 0.4903 | 0.2654 | 0.5082 |

**Model Selection Rationale:** `HistGradientBoosting (Balanced)` ranks first on both **Test ROC-AUC (`0.5252`)** and **Balanced Accuracy (`0.5258`)**, while maintaining strong **Test PR-AUC (`0.2812`)** and **Test F1 (`0.3496`)**. Although `Decision Tree (Balanced)` attains a slightly higher F1 (`0.3531`) via aggressive positive predictions (`Recall = 0.5676`), its overall ranking discrimination falls below random (`Test ROC-AUC = 0.4990`, `Balanced Accuracy = 0.4963`).

### 5.2 Confusion Matrix Analysis (`HistGradientBoosting (Balanced)`)
On the 1,600-sample hold-out test set at the default `0.50` probability threshold:

| Actual \ Predicted | Predicted Retained (`0`) | Predicted Churned (`1`) | Total |
| :--- | :---: | :---: | :---: |
| **Actual Retained (`0`)** | **703** (True Negative) | **483** (False Positive) | 1,186 |
| **Actual Churned (`1`)** | **224** (False Negative) | **190** (True Positive) | 414 |

- **True Positive Rate (Churn Recall):** `190 / 414 = 45.89%` — nearly half of all churners are flagged for retention outreach.
- **True Negative Rate (Specificity):** `703 / 1,186 = 59.27%`.
- **Precision (Churned):** `190 / (190 + 483) = 28.23%` (compared against the `25.89%` dataset base rate).
- **Overall Accuracy:** `(703 + 190) / 1,600 = 55.81%`, reflecting the intentional recall-oriented tradeoff induced by balanced class weighting.

### 5.3 Permutation Feature Importance Insights
Permutation importance (`n_repeats=10`, `scoring="roc_auc"`, `random_state=42`) computed on `HistGradientBoosting (Balanced)` over the hold-out test set quantifies each raw feature's contribution to ROC-AUC:

| Rank | Feature | Mean ROC-AUC Drop | Importance Std | Normalized Positive Share |
| :---: | :--- | :---: | :---: | :---: |
| 1 | `listening_time` | `+0.01141` | `0.00515` | 29.66% |
| 2 | `skip_rate` | `+0.00897` | `0.00665` | 23.32% |
| 3 | `gender` | `+0.00862` | `0.00352` | 22.39% |
| 4 | `songs_played_per_day` | `+0.00324` | `0.00624` | 8.41% |
| 5 | `ads_listened_per_week` | `+0.00294` | `0.00190` | 7.64% |
| 6 | `subscription_type` | `+0.00255` | `0.00425` | 6.62% |
| 7 | `age` | `+0.00076` | `0.00729` | 1.97% |
| 8 | `offline_listening` | `-0.00006` | `0.00013` | 0.00% |
| 9 | `device_type` | `-0.00128` | `0.00465` | 0.00% |
| 10 | `country` | `-0.00194` | `0.00668` | 0.00% |

Listening duration (`listening_time`) and playback friction (`skip_rate`) account for over **52%** of the positive permutation signal, whereas `offline_listening`, `device_type`, and `country` exhibit negligible or slightly negative permutation importance on the hold-out split.

---

## 6. Conclusion & Future Scope

### 6.1 Conclusion
This project successfully delivers a clean, reproducible, and leakage-free Machine Learning pipeline for Spotify user churn prediction, paired with a serialized model (`artifacts/churn_model.joblib`) and Flask web dashboard (`app.py`). Empirical EDA established zero missing/duplicate records alongside strict Free-vs-Paid structural constraints, while cost-sensitive benchmarking prevented majority-class collapse and identified `HistGradientBoosting (Balanced)` (`Test ROC-AUC = 0.5252`, `Balanced Accuracy = 0.5258`, `Recall = 0.4589`) as the top-performing classifier. Because the underlying Kaggle synthetic dataset contains weak linear and interaction signals (`|r| <= 0.0161`), all models remain near the `0.50–0.53` ROC-AUC ceiling—demonstrating why rigorous leakage control and honest metric reporting are essential in applied ML.

### 6.2 Future Scope
1. **Richer Behavioral & Temporal Features:** Incorporate longitudinal session trends (e.g., 7-day vs. 30-day listening decay, payment failure history, playlist creation rate, and customer support tickets) where real-world churn signals are substantially stronger.
2. **Probability Calibration & Threshold Optimization:** Apply Platt scaling or isotonic regression (`CalibratedClassifierCV`) and tune decision thresholds against retention-campaign ROI (balancing outreach cost vs. customer lifetime value).
3. **Hyperparameter Tuning & Ensembling:** Explore Bayesian hyperparameter optimization (`Optuna` / `RandomizedSearchCV`) and soft-voting ensembles combining `HistGradientBoosting` and `RandomForest`.
4. **Production Monitoring:** Track population stability index (PSI) and feature drift in the Flask inference API (`app.py`) to trigger automated retraining via `train_model.py`.
