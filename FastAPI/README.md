# Scoring App (FastAPI)

Backend and web UI that serve the deployed credit-risk model (CatBoost v4, trained without `CODE_GENDER`) from the [main project](../README.md).

## What it does

| Mode | Input | Output |
|---|---|---|
| **Existing customer** | Customer ID from the demo holdout lookup (all 738 model features available) | Default probability, decision at the cost-based threshold (0.6527), top-5 SHAP reasons in plain language, PDF report |
| **New applicant** | Manual form, no credit history (gender is not asked) | Probability is shown for reference only; decision is always **"Perlu Verifikasi Manual"** (manual verification required), because this input combination appears in 0 of 307,511 training rows |

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Web interface |
| `POST` | `/predict/existing` | Score an existing customer |
| `POST` | `/predict/new` | Score a new applicant |
| `POST` | `/predict/existing/report` | PDF report, existing customer |
| `POST` | `/predict/new/report` | PDF report, new applicant |
| `GET` | `/health` | Health check (includes model name and threshold) |
| `GET` | `/docs` | Interactive API docs (Swagger UI) |

## Run locally

Requires Python 3.11+. Run all commands from this `FastAPI/` folder.

```bash
pip install -r requirements.txt
cp .env.example .env          # Windows: copy .env.example .env
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 for the web UI or http://127.0.0.1:8000/docs for the API docs.

The model (`app/ml/catboost_v4_nogender.cbm`, ~880 KB, CatBoost native format), its metadata (`app/ml/model_metadata.json`) and the demo customer lookup (`app/data/demo_lookup.csv.gz`) are included, so no training is needed to run the app. The app does not import any training code.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

26 tests cover input validation, both prediction modes, SHAP reasons, PDF export, the 404/422 error paths, and a check that the model does not use `CODE_GENDER`. They also run on every push via GitHub Actions.

## Configuration

All settings live in `.env` (see [`.env.example`](.env.example)): model, metadata and lookup paths, log level and allowed CORS origins.

The decision threshold is read from `app/ml/model_metadata.json`, so it always matches the model it was computed for. `DECISION_THRESHOLD` in `.env` is an optional override; leave it unset unless you mean to change the business rule.

## Structure

```
app/
├── main.py          # App setup, startup (loads and validates model + metadata), health check
├── api/predict.py   # Prediction and PDF-report routes
├── schemas/         # Pydantic request/response models
├── services/        # Prediction, SHAP explanations, PDF generation
├── core/            # Settings, model store, feature lookup, logging, exceptions
├── ml/              # catboost_v4_nogender.cbm + model_metadata.json
├── data/            # Demo customer lookup (holdout rows)
├── templates/, static/   # Web UI
tests/               # Schema tests + end-to-end API tests
```
