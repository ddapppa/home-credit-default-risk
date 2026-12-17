# FastAPI/app/core/model_store.py
"""
Satu-satunya tempat aplikasi memuat model dan metadatanya.

Model disimpan dalam format native CatBoost (.cbm) + model_metadata.json:
- tidak bergantung pada pickle/joblib (dulu pipeline sklearn ter-pickle dengan
  path modul "modeling.train", sehingga app butuh folder shim palsu);
- daftar fitur, fitur kategorikal, threshold, dan metrik ikut tersimpan di
  metadata, jadi tidak ada angka yang di-hardcode di kode aplikasi.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache

from catboost import CatBoostClassifier

from app.core.config import get_settings
from app.core.exceptions import ModelNotLoadedError

logger = logging.getLogger("home_credit_api")
settings = get_settings()

# Fitur yang tidak boleh dipakai model. Dicek saat startup: kalau ada model
# yang tidak sengaja dilatih dengan fitur ini, aplikasi menolak jalan.
PROTECTED_FEATURES = {"CODE_GENDER"}


@lru_cache
def load_model_metadata() -> dict:
    path = settings.resolved_model_metadata_path
    try:
        with open(path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except Exception as e:  # noqa: BLE001
        raise ModelNotLoadedError(f"Gagal membaca metadata model {path}: {e}") from e

    missing = {"features", "cat_features", "decision_threshold"} - metadata.keys()
    if missing:
        raise ModelNotLoadedError(f"Metadata model {path} tidak lengkap, key hilang: {sorted(missing)}")

    leaked = PROTECTED_FEATURES & set(metadata["features"])
    if leaked:
        raise ModelNotLoadedError(f"Model memakai fitur yang dilarang: {sorted(leaked)}")
    return metadata


@lru_cache
def load_model() -> CatBoostClassifier:
    path = settings.resolved_model_path
    try:
        model = CatBoostClassifier()
        model.load_model(str(path))
    except Exception as e:  # noqa: BLE001
        raise ModelNotLoadedError(f"Gagal load model {path}: {e}") from e

    metadata = load_model_metadata()
    if list(model.feature_names_) != list(metadata["features"]):
        raise ModelNotLoadedError(
            "Urutan/daftar fitur di model .cbm tidak sama dengan model_metadata.json "
            f"({len(model.feature_names_)} vs {len(metadata['features'])} fitur)."
        )
    logger.info(f"Model {metadata.get('model_name', path.name)} dimuat ({len(metadata['features'])} fitur).")
    return model


def get_feature_columns() -> list[str]:
    return list(load_model_metadata()["features"])


def get_cat_features() -> list[str]:
    return list(load_model_metadata()["cat_features"])


def get_model_name() -> str:
    return load_model_metadata().get("model_name", "catboost")


def get_decision_threshold() -> float:
    if settings.decision_threshold is not None:
        return float(settings.decision_threshold)
    return float(load_model_metadata()["decision_threshold"])
