# FastAPI/app/core/config.py
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# BASE_DIR = folder FastAPI/ (config.py ada di FastAPI/app/core/).
# Semua path di bawah ini relatif terhadap folder FastAPI/.
BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        protected_namespaces=("settings_",),
    )

    # --- App Metadata ---
    app_name: str = "Home Credit Default Risk API"
    app_version: str = "2.0.0"
    environment: str = "local"  # "local" | "production"

    # --- Server ---
    host: str = "127.0.0.1"
    port: int = 8000
    debug: bool = False

    # --- Artefak model (relatif terhadap BASE_DIR) ---
    # Model disimpan dalam format native CatBoost (.cbm), bukan pickle, supaya
    # tidak bergantung pada path modul Python saat training.
    model_path: str = "app/ml/catboost_v4_nogender.cbm"
    model_metadata_path: str = "app/ml/model_metadata.json"
    demo_lookup_path: str = "app/data/demo_lookup.csv.gz"

    # --- Threshold keputusan ---
    # Kosong = pakai threshold yang tersimpan di model_metadata.json (dihitung
    # dari prediksi out-of-fold, biaya FN:FP = 5:1). Isi hanya untuk override.
    decision_threshold: float | None = None

    # --- Logging ---
    log_level: str = "INFO"

    # --- CORS ---
    allowed_origins: str = "http://127.0.0.1:8000,http://localhost:8000"

    @property
    def resolved_model_path(self) -> Path:
        return BASE_DIR / self.model_path

    @property
    def resolved_model_metadata_path(self) -> Path:
        return BASE_DIR / self.model_metadata_path

    @property
    def resolved_demo_lookup_path(self) -> Path:
        return BASE_DIR / self.demo_lookup_path

    @property
    def origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]

    def model_post_init(self, __context) -> None:
        if self.environment == "production" and self.debug:
            self.debug = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
