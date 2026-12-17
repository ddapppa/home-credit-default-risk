# FastAPI/app/services/prediction_service.py
import logging

from app.core.feature_lookup import build_new_applicant_features, get_existing_applicant_features
from app.core.model_store import get_decision_threshold, load_model
from app.schemas.applicant import ApplicantModeNew, ApplicationContext, PredictionResponse
from app.services.explainability_service import get_shap_reasons

logger = logging.getLogger("home_credit_api")


NEW_APPLICANT_DISCLAIMER = (
    "PERINGATAN: Kombinasi data nasabah baru ini (tanpa histori kredit apa pun DAN tanpa skor "
    "eksternal EXT_SOURCE sama sekali) telah divalidasi TIDAK PERNAH ditemukan pada 307.511 data "
    "training model (0 dari 307.511 baris memiliki kombinasi identik). Probabilitas yang "
    "ditampilkan adalah hasil ekstrapolasi model ke wilayah data yang belum pernah dipelajari, "
    "sehingga TIDAK dijadikan dasar keputusan otomatis. Sistem mewajibkan verifikasi manual penuh "
    "(dokumen usaha, referensi pihak ketiga, survei lapangan) untuk semua nasabah baru, terlepas "
    "dari nilai probabilitas yang muncul."
)


def _predict_proba(X) -> float:
    return float(load_model().predict_proba(X)[:, 1][0])


# Mode Existing: data histori lengkap (termasuk EXT_SOURCE dan agregat biro),
# jadi keputusan langsung mengikuti threshold model.
def predict_existing(sk_id_curr: int) -> PredictionResponse:
    X = get_existing_applicant_features(sk_id_curr)
    probability = _predict_proba(X)
    threshold = get_decision_threshold()
    keputusan = "REVIEW/REJECT" if probability >= threshold else "APPROVE"

    logger.info(f"[existing] SK_ID_CURR={sk_id_curr} proba={probability:.4f} keputusan={keputusan}")

    try:
        reasons = get_shap_reasons(load_model(), X)
    except Exception as e:  # noqa: BLE001 — alasan SHAP opsional, prediksi tetap dikirim
        logger.warning(f"Gagal menghitung SHAP reasons untuk SK_ID_CURR={sk_id_curr}: {e}")
        reasons = None

    return PredictionResponse(
        mode="existing",
        probability_default=probability,
        threshold=threshold,
        keputusan=keputusan,
        disclaimer=None,
        reasons=reasons,
        context=None,
    )


# Mode Baru: input SELALU out-of-distribution (EXT_SOURCE + seluruh histori NaN
# sekaligus, tervalidasi 0/307.511 baris training). Keputusan dikunci
# REVIEW/REJECT, tidak pernah auto-APPROVE, berapa pun probabilitasnya.
def predict_new(
    applicant: ApplicantModeNew, context: ApplicationContext | None = None
) -> PredictionResponse:
    X = build_new_applicant_features(applicant)
    probability = _predict_proba(X)
    threshold = get_decision_threshold()
    keputusan = "REVIEW/REJECT"

    logger.info(f"[new] proba={probability:.4f} keputusan={keputusan} (forced review — out-of-distribution)")

    return PredictionResponse(
        mode="new",
        probability_default=probability,
        threshold=threshold,
        keputusan=keputusan,
        disclaimer=NEW_APPLICANT_DISCLAIMER,
        context=context,
    )
