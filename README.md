<div align="center">

# Home Credit Default Risk: Cost-Aware Credit Scoring

**End-to-end credit risk model (CatBoost + SHAP) with a cost-based decision threshold, out-of-distribution guarding and a FastAPI scoring app.**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2-FFCC00)
![SHAP](https://img.shields.io/badge/SHAP-0.51-8A2BE2)
[![tests](https://github.com/ddapppa/home-credit-default-risk/actions/workflows/tests.yml/badge.svg)](https://github.com/ddapppa/home-credit-default-risk/actions/workflows/tests.yml)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)

</div>

<div align="center">
<img src="reports/figures/demo.gif" alt="Demo: existing-customer lookup with SHAP reasons, and new-applicant form locked to manual review" width="85%">
<br><sub>Local demo of the FastAPI app: existing-customer mode (prediction + SHAP reasons + PDF report) and new-applicant mode (always routed to manual review).</sub>
</div>

---

## Highlights

- **ROC-AUC 0.7842** on a 61,503-row holdout set that was frozen before any modeling (stratified 80/20 split).
- **14 models compared** with 5-fold cross-validation across three feature-engineering iterations (66 → 574 → 739 features); CatBoost v3 selected.
- **Gender removed from the model:** the deployed model (CatBoost v4) is retrained without `CODE_GENDER`. It costs 0.002 ROC-AUC and roughly halves the gap in how often defaulters and good customers of each gender are flagged ([details](#fairness-audit-gender)).
- **Cost-based threshold 0.6527** instead of the default 0.5, derived from a 5:1 false-negative : false-positive cost ratio and computed **only from out-of-fold predictions** (never tuned on the holdout).
- **Knows its own limits:** applicants with no credit history form a combination that appears in **0 of 307,511** training rows, so the app never auto-approves them and routes them to manual review.
- **Explainable decisions:** top-5 SHAP reasons per prediction, translated into plain-language sentences for non-technical underwriters, plus a downloadable PDF report.

---

## 1. Problem

Lenders lose money in two different ways:

| Error | What happens | Cost |
|---|---|---|
| **False negative** (approve someone who defaults) | Principal and interest are lost | High |
| **False positive** (reject someone who would repay) | Potential interest is lost to a competitor | Lower |

Home Credit wants to extend credit to people with little or no formal credit history without letting default risk grow uncontrollably. The task is a binary classification problem: estimate the probability that an applicant will have payment difficulties (`TARGET = 1`), then turn that probability into a decision that reflects the unequal cost of the two errors.

## 2. Approach

```
Kaggle tables (application, bureau, previous_application, installments, POS/cash, credit card)
        │
        ▼
Cleaning ─► Feature engineering v1 → v2 → v3 (66 → 574 → 739 features, IV ranking + correlation checks)
        │
        ▼
5-fold CV model comparison (14 models)  ─►  CatBoost v3
        │
        ▼
Fairness retrain without CODE_GENDER (same folds and parameters)  ─►  CatBoost v4 (738 features)
        │
        ▼
Out-of-fold predictions ─► cost-based threshold (FN:FP = 5:1) ─► 0.6527
        │
        ▼
Single blind evaluation on the frozen holdout (61,503 rows)
        │
        ▼
FastAPI app: existing-customer mode (SHAP reasons, PDF)  |  new-applicant mode (manual review)
```

## 3. Data

[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data) (Kaggle): 307,511 labelled applications plus the applicants' external bureau records, previous applications and repayment histories. Raw data is **not** included in this repository; download it from Kaggle into `data/raw/`.

| File | Content |
|---|---|
| `application_train.csv` | Main application data with `TARGET` |
| `bureau.csv`, `bureau_balance.csv` | Credit history at other institutions |
| `previous_application.csv` | Earlier applications at Home Credit |
| `POS_CASH_balance.csv`, `credit_card_balance.csv`, `installments_payments.csv` | Monthly balances and instalment payments |
| `HomeCredit_columns_description.csv` | Column dictionary (included in `data/raw/`) |

## 4. Results

### Final model on the frozen holdout set

| Metric | **CatBoost v4, no gender (deployed)** | CatBoost v3, with gender |
|---|---|---|
| Features | 738 | 739 |
| Threshold (cost-based, from OOF) | 0.6527 | 0.6669 |
| ROC-AUC | **0.7842** | 0.7862 |
| PR-AUC (baseline default rate ≈ 0.081) | 0.2830 | 0.2838 |
| Precision | 26.9% | 27.9% |
| Recall | 45.7% | 44.6% |
| F1-score | 0.339 | 0.343 |

Both models use the same frozen split, folds, hyperparameters and threshold method; the only difference is the `CODE_GENDER` column. The ROC/PR curves below are from the v3 evaluation notebook.

<p align="center">
<img src="reports/figures/ROC%20Curve%20dan%20PR%20Curve%20Eval%20Kedua.png" alt="ROC and precision-recall curves on the holdout set" width="85%">
</p>

### Model comparison (5-fold cross-validation on the development set)

| Model | Features | CV ROC-AUC | CV PR-AUC |
|---|---|---|---|
| **CatBoost v3 (selected)** | 739 | **0.7829 ± 0.0020** | **0.2720** |
| CatBoost v4, no gender (deployed) | 738 | 0.7810 ± 0.0020 | 0.2703 |
| LightGBM v3 | 739 | 0.7810 ± 0.0020 | 0.2702 |
| CatBoost v2 | 574 | 0.7795 ± 0.0021 | 0.2690 |
| XGBoost v3 | 739 | 0.7777 ± 0.0023 | 0.2646 |
| LightGBM v2 | 574 | 0.7775 ± 0.0019 | 0.2664 |
| CatBoost v1 | 66 | 0.7594 ± 0.0016 | 0.2436 |
| Logistic Regression | 66 | 0.7475 ± 0.0020 | 0.2248 |
| Random Forest | 66 | 0.7441 ± 0.0021 | 0.2187 |
| Decision Tree | 66 | 0.5388 ± 0.0052 | 0.0912 |

Each feature-engineering iteration added measurable signal (CatBoost: 0.759 → 0.780 → 0.783). The full list of runs is in [`reports/model_summary.csv`](reports/model_summary.csv) and [`notebooks/11_evaluation.ipynb`](notebooks/11_evaluation.ipynb).

### What drives the predictions (SHAP, holdout sample)

<p align="center">
<img src="reports/figures/Beeswarm%20Plot%20(Global%20Importance)%20Eval%20Kedua.png" alt="SHAP beeswarm plot of global feature importance" width="60%">
</p>

The three external credit scores (`EXT_SOURCE_2`, `EXT_SOURCE_3`, `EXT_SOURCE_1`) dominate, followed by annuity amount, employment length and instalment behaviour. (Plot from the v3 model; the v4 feature-importance ranking has the same top three.)

### Fairness audit (gender)

The v3 model used `CODE_GENDER` as a feature. I retrained it without that column ([`scripts/retrain_without_gender.py`](scripts/retrain_without_gender.py)) and compared both models on the same holdout, split by gender, each at its own cost-based threshold:

| Holdout (61,503 rows) | v3 with gender: F | v3 with gender: M | **v4 no gender: F** | **v4 no gender: M** |
|---|---|---|---|---|
| Customers | 40,563 | 20,940 | 40,563 | 20,940 |
| Actual default rate | 7.0% | 10.2% | 7.0% | 10.2% |
| Approved automatically | 89.9% | 81.7% | 88.0% | 82.9% |
| Defaulters caught (TPR) | 38.9% | 52.2% | 42.7% | 49.7% |
| Good customers flagged (FPR) | 8.0% | 14.4% | 9.6% | 13.4% |
| ROC-AUC within group | 0.779 | 0.787 | 0.778 | 0.785 |

- The approval-rate gap fell from 8.1 to 5.2 percentage points, the TPR gap from 13.3 to 7.0 points, and the FPR gap from 6.5 to 3.8 points.
- The gaps do not reach zero. Men in this data default more often (10.2% vs 7.0%), and other features can still act as proxies for gender. Removing the column is a first step, not proof of fairness.
- Full numbers, including the same audit on out-of-fold predictions: [`reports/gender_fairness_comparison.json`](reports/gender_fairness_comparison.json).

## 5. Key Decisions

**1. A threshold based on business cost, not 0.5.** A 0.5 cut-off silently assumes both errors cost the same. With a 5:1 cost ratio the optimal threshold, computed from out-of-fold predictions only, is **0.6527** for the deployed model (0.6669 for v3). The holdout set is only used to evaluate, never to tune.

**2. Refusing to guess outside the data.** In new-applicant mode (manual form, no credit history, no external scores) the input combination appears in **0 of 307,511** training rows. A gradient-boosting model will still output a probability, but it has no empirical basis, so the app always returns **"Perlu Verifikasi Manual"** (manual verification required) for these applicants.

**3. Not using gender to decide credit.** Gender was a model feature in v3, and the app hid it from the SHAP reasons, so it influenced decisions without being shown. v4 drops it from training and from the application form; the app refuses to start if a model containing `CODE_GENDER` is loaded.

**4. Explanations a credit officer can read.** Each existing-customer prediction lists up to five SHAP reasons (minimum 1.5% contribution), each rendered as a sentence such as *"40% of the applicant's previous credit applications were rejected, which increases risk."* Details: [`docs/explainability.md`](docs/explainability.md).

## 6. Scoring App (FastAPI)

| Endpoint | Purpose |
|---|---|
| `GET /` | Web interface |
| `POST /predict/existing` | Score an existing customer by ID, with SHAP reasons |
| `POST /predict/new` | Score a new applicant from a manual form (always manual review) |
| `POST /predict/existing/report`, `POST /predict/new/report` | Download the result as a PDF |
| `GET /health` | Health check |

The app ships with 26 `pytest` tests (input validation, both prediction modes, SHAP reasons, PDF export, and a check that the model does not use gender) that run on every push via GitHub Actions. The model is stored in CatBoost's native `.cbm` format with a `model_metadata.json` (feature list, decision threshold, metrics), so the app does not depend on pickled training code. Public hosting was tried on Vercel and Hugging Face Spaces but dropped: the ML stack exceeds Vercel's 500 MB function limit, and Docker Spaces now require a paid plan. See [`FastAPI/README.md`](FastAPI/README.md) to run it locally.

## 7. Limitations

- **Portfolio project**, not a production credit system; the 5:1 cost ratio is an explicit assumption, not a figure from a real lender.
- **Fairness is only partly addressed:** gender is no longer a feature, but proxy effects remain (see the audit above). Age (`DAYS_BIRTH`) and family status are still features; a real deployment would need a legal review of every protected attribute and ongoing monitoring.
- Amounts in the dataset have no official currency. The app's form labels them in rupiah for the demo, but the model was trained on Kaggle's original scale.
- SHAP reasons are only shown in existing-customer mode; new applicants are out of distribution and are routed to manual review instead.
- The demo runs locally only (see Section 6).

## 8. Project Structure

```
├── notebooks/            # 00 problem definition → 01 EDA → … → 11 final evaluation
├── src/                  # Reusable package: cleaning, feature engineering v1–v3, modeling
├── data/
│   ├── raw/              # Kaggle data goes here (only the column dictionary is versioned)
│   └── processed/        # Frozen holdout split, CV folds, feature metadata
├── reports/
│   ├── model_summary.csv # Cross-validation metrics for every model
│   └── figures/          # EDA, evaluation and SHAP plots, demo GIF
├── docs/                 # Explainability, project story and full process report (Indonesian)
├── scripts/              # retrain_without_gender.py: fairness retrain + comparison report
├── FastAPI/              # Scoring app: API, web UI, PDF reports, tests, model artifact (.cbm)
├── .github/workflows/    # CI: runs the API tests on every push
├── build_demo_lookup.py  # Builds the demo customer lookup used by the app
├── pyproject.toml
└── requirements.txt
```

## 9. How to Run

```bash
git clone https://github.com/ddapppa/home-credit-default-risk.git
cd home-credit-default-risk
pip install -r requirements.txt
pip install -e .
```

1. Download the Kaggle data into `data/raw/`.
2. Run the notebooks in order, starting from `notebooks/01_Eda.ipynb`.
3. Retrain the deployed model and reproduce the fairness comparison: `python scripts/retrain_without_gender.py` (about 20 minutes on a laptop CPU).
4. To start the scoring app, follow [`FastAPI/README.md`](FastAPI/README.md). The app has its own lighter `requirements.txt` and does not need the steps above.

## 10. Tech Stack

Python · pandas · scikit-learn · CatBoost · LightGBM · XGBoost · Optuna · SHAP · FastAPI · Pydantic · pytest · GitHub Actions

## 11. Further Reading (Indonesian)

- [`docs/storytelling.md`](docs/storytelling.md): the problem, approach and hard decisions, told as a story
- [`docs/explainability.md`](docs/explainability.md): how SHAP reasons are produced and phrased
- [`docs/process_report.md`](docs/process_report.md): full data-science process report

## Author

**Daffa Nayottama**
[LinkedIn](https://www.linkedin.com/in/daffanayottama/) · [GitHub](https://github.com/ddapppa) · daffanayottama123@gmail.com
