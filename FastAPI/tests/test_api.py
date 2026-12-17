# tests/test_api.py
"""
Tes end-to-end endpoint FastAPI memakai model asli di app/ml/.

Yang dijaga:
- aplikasi bisa start (model + metadata valid, fitur konsisten);
- model TIDAK memakai CODE_GENDER;
- Mode Existing: keputusan konsisten dengan threshold, alasan SHAP valid;
- Mode Baru: selalu REVIEW/REJECT + disclaimer (guard out-of-distribution);
- endpoint PDF mengembalikan file PDF sungguhan.
"""
from datetime import date

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.model_store import get_decision_threshold, get_feature_columns, load_model_metadata
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # "with" menjalankan lifespan (load model saat startup)
        yield c


@pytest.fixture(scope="module")
def existing_id() -> int:
    ids = pd.read_csv(get_settings().resolved_demo_lookup_path, usecols=["SK_ID_CURR"], nrows=5)
    return int(ids["SK_ID_CURR"].iloc[0])


@pytest.fixture
def new_applicant_payload():
    return {
        "applicant": {
            "name_contract_type": "Cash loans",
            "flag_own_car": "N",
            "flag_own_realty": "Y",
            "name_type_suite": "Unaccompanied",
            "name_income_type": "Working",
            "name_education_type": "Higher education",
            "name_family_status": "Married",
            "name_housing_type": "House / apartment",
            "status_pekerjaan": "Bekerja",
            "occupation_type": "Core staff",
            "organization_type": "Business Entity Type 3",
            "tanggal_mulai_kerja": date(2020, 1, 1).isoformat(),
            "cnt_children": 1,
            "cnt_fam_members": 3,
            "amt_income_total": 8_000_000,
            "amt_credit": 50_000_000,
            "amt_annuity": 2_000_000,
            "tanggal_lahir": date(1990, 5, 17).isoformat(),
        },
        "context": {"tujuan_dana": "Renovasi rumah"},
    }


# ----------------------------------------------------------------- model & metadata
def test_model_does_not_use_gender():
    assert "CODE_GENDER" not in get_feature_columns()
    assert "CODE_GENDER" not in load_model_metadata()["cat_features"]


def test_threshold_comes_from_metadata():
    assert get_decision_threshold() == pytest.approx(load_model_metadata()["decision_threshold"])
    assert 0.0 < get_decision_threshold() < 1.0


# ----------------------------------------------------------------- basic endpoints
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["decision_threshold"] == pytest.approx(get_decision_threshold())


def test_index_page_has_no_gender_field(client):
    r = client.get("/")
    assert r.status_code == 200
    assert 'name="code_gender"' not in r.text


# ----------------------------------------------------------------- Mode Existing
def test_predict_existing(client, existing_id):
    r = client.post("/predict/existing", json={"sk_id_curr": existing_id})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "existing"
    assert 0.0 <= body["probability_default"] <= 1.0
    expected = "REVIEW/REJECT" if body["probability_default"] >= body["threshold"] else "APPROVE"
    assert body["keputusan"] == expected

    reasons = body["reasons"]
    assert reasons, "SHAP reasons seharusnya terisi untuk Mode Existing"
    assert len(reasons) <= 5
    assert all(abs(x["contribution_pct"]) >= 1.5 for x in reasons)
    assert all(x["feature"] in get_feature_columns() for x in reasons)


def test_predict_existing_unknown_id_returns_404(client):
    r = client.post("/predict/existing", json={"sk_id_curr": -1})
    assert r.status_code == 404
    assert r.json()["error"] == "sk_id_not_found"


def test_predict_existing_rejects_non_integer_id(client):
    r = client.post("/predict/existing", json={"sk_id_curr": "abc"})
    assert r.status_code == 422


# ----------------------------------------------------------------- Mode Baru
def test_predict_new_is_always_manual_review(client, new_applicant_payload):
    r = client.post("/predict/new", json=new_applicant_payload)
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "new"
    assert body["keputusan"] == "REVIEW/REJECT"
    assert body["disclaimer"]
    assert body["context"]["tujuan_dana"] == "Renovasi rumah"


def test_predict_new_ignores_legacy_gender_field(client, new_applicant_payload):
    """Client lama yang masih mengirim code_gender tetap dilayani; field-nya diabaikan."""
    without = client.post("/predict/new", json=new_applicant_payload).json()
    new_applicant_payload["applicant"]["code_gender"] = "F"
    with_gender = client.post("/predict/new", json=new_applicant_payload).json()
    assert with_gender["probability_default"] == pytest.approx(without["probability_default"])


def test_predict_new_validation_error(client, new_applicant_payload):
    new_applicant_payload["applicant"]["amt_income_total"] = 100
    r = client.post("/predict/new", json=new_applicant_payload)
    assert r.status_code == 422


# ----------------------------------------------------------------- PDF
def test_pdf_existing(client, existing_id):
    r = client.post("/predict/existing/report", json={"sk_id_curr": existing_id})
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.content.startswith(b"%PDF")


def test_pdf_new(client, new_applicant_payload):
    r = client.post("/predict/new/report", json=new_applicant_payload)
    assert r.status_code == 200
    assert r.content.startswith(b"%PDF")
