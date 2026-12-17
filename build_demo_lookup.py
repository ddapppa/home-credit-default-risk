"""
build_demo_lookup.py

Membuat FastAPI/app/data/demo_lookup.csv.gz: baris fitur nasabah HOLDOUT
(test_ids) yang dipakai Mode Existing di aplikasi.

Kolom = SK_ID_CURR + daftar fitur model di FastAPI/app/ml/model_metadata.json,
jadi fitur yang tidak dipakai model (mis. CODE_GENDER) tidak ikut tersimpan.

Jalankan dari root repo:
    conda activate Homecreadit
    python build_demo_lookup.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import config  # noqa: E402

MODEL_METADATA_PATH = PROJECT_ROOT / "FastAPI" / "app" / "ml" / "model_metadata.json"
OUTPUT_PATH = PROJECT_ROOT / "FastAPI" / "app" / "data" / "demo_lookup.csv.gz"


def main() -> None:
    with open(MODEL_METADATA_PATH, encoding="utf-8") as f:
        feature_cols = json.load(f)["features"]
    with open(config.HOLDOUT_SPLIT_PATH, encoding="utf-8") as f:
        test_ids = set(json.load(f)["test_ids"])

    print("Loading application_train_featured_v3.csv ...")
    output_cols = [config.ID_COLUMN] + feature_cols
    df = pd.read_csv(config.PROCESSED_DATA_DIR / "application_train_featured_v3.csv", usecols=output_cols)
    demo = df[df[config.ID_COLUMN].isin(test_ids)][output_cols].reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    demo.to_csv(OUTPUT_PATH, index=False, compression="gzip")

    print(f"Selesai: {len(demo):,} baris, {len(output_cols)} kolom -> {OUTPUT_PATH}")
    print(f"Contoh SK_ID_CURR untuk dites: {demo[config.ID_COLUMN].head(5).tolist()}")


if __name__ == "__main__":
    main()
