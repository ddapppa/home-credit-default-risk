# Scoring App (FastAPI)

Backend and web UI that serve the final CatBoost v3 credit-risk pipeline from the [main project](../README.md).

## What it does

| Mode | Input | Output |
|---|---|---|
| **Existing customer** | Customer ID from the demo holdout lookup (all 739 features available) | Default probability, decision at threshold 0.6669, top-5 SHAP reasons in plain language, PDF report |
| **New applicant** | Manual form, no credit history | Probability is shown for reference only; decision is always **"Perlu Verifikasi Manual"** (manual verification required), because this input combination appears in 0 of 307,511 training rows |

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Web interface |
| `POST` | `/predict/existing` | Score an existing customer |
| `POST` | `/predict/new` | Score a new applicant |
| `POST` | `/predict/existing/report` | PDF report, existing customer |
| `POST` | `/predict/new/report` | PDF report, new applicant |
| `GET` | `/health` | Health check |
| `GET` | `/docs` | Interactive API docs (Swagger UI) |

## Run locally

Requires Python 3.11+. Run all commands from this `FastAPI/` folder.

```bash
pip install -r requirements.txt
cp .env.example .env          # Windows: copy .env.example .env
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 for the web UI or http://127.0.0.1:8000/docs for the API docs.

The model artifact (`app/ml/catboost_v3_pipeline.joblib`, ~860 KB) and the demo customer lookup (`app/data/demo_lookup.csv.gz`) are included, so no training is needed to run the app.

## Tests

```bash
pytest tests/
```

## Configuration

All settings live in `.env` (see [`.env.example`](.env.example)): model and lookup paths, decision threshold (`DECISION_THRESHOLD=0.6669`, frozen from out-of-fold predictions; do not tune it on the holdout), log level and allowed CORS origins.

## Structure

```
app/
├── main.py          # App factory, startup (loads model + feature list), health check
├── api/predict.py   # Prediction and PDF-report routes
├── schemas/         # Pydantic request/response models
├── services/        # Prediction, SHAP explanations, PDF generation
├── core/            # Settings, logging, feature lookup, exceptions
├── ml/              # Model artifact + feature metadata
├── data/            # Demo customer lookup
├── templates/, static/   # Web UI
modeling/            # Minimal CatBoostColumnSelector copy needed by joblib.load()
tests/               # Schema unit tests
```
