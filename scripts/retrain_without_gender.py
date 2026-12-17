"""
scripts/retrain_without_gender.py

Retrain CatBoost v3 TANPA fitur CODE_GENDER, lalu bandingkan dengan model v3
lama (yang memakai CODE_GENDER) pada holdout yang sama, termasuk audit
fairness per gender.

Protokol dibuat identik dengan v3 supaya perbandingannya adil:
- dataset   : data/processed/application_train_featured_v3.csv
- fitur     : tree_features_v3 dikurangi CODE_GENDER (738 fitur)
- split     : holdout_split.json + cv_folds.json yang sudah dibekukan
- parameter : iterations=1000, learning_rate=0.05, scale_pos_weight dari
              development set, early stopping 100 pada AUC, seed 42
- final     : retrain pada seluruh development set dengan
              iterations = rata-rata best_iteration 5 fold
- threshold : cost-based FN:FP = 5:1 dari prediksi out-of-fold (bukan holdout)

Jalankan dari root repo:
    conda activate Homecreadit
    python scripts/retrain_without_gender.py

Output (folder models/ di-gitignore):
    models/catboost_v4_nogender/catboost_v4_nogender.cbm
    models/catboost_v4_nogender/catboost_v4_nogender_oof.csv
    models/catboost_v4_nogender/model_metadata.json
    models/catboost_v4_nogender/comparison_report.json
"""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402
from modeling.train import (  # noqa: E402
    _split_categorical_numeric,
    compute_scale_pos_weight,
    evaluate_predictions,
)

import catboost  # noqa: E402
from catboost import CatBoostClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

PROTECTED_FEATURE = "CODE_GENDER"
MODEL_NAME = "catboost_v4_nogender"
COST_FN, COST_FP = 5.0, 1.0
OLD_THRESHOLD = 0.6669
OLD_PIPELINE_PATH = ROOT / "models" / "catboost_v3" / "catboost_v3_pipeline.joblib"
OLD_OOF_PATH = ROOT / "models" / "catboost_v3" / "catboost_v3_oof.csv"
OUT_DIR = ROOT / "models" / MODEL_NAME


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def cost_optimal_threshold(y_true, y_proba, cost_fn=COST_FN, cost_fp=COST_FP) -> dict:
    """Threshold dengan biaya total minimum (cost_fn*FN + cost_fp*FP).

    Versi tervektorisasi dari loop di notebooks/11_evaluation.ipynb: kandidat
    threshold = setiap nilai probabilitas unik, prediksi positif = proba >= t.
    """
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)
    order = np.argsort(-y_proba, kind="mergesort")
    p_sorted, y_sorted = y_proba[order], y_true[order]
    tp_cum = np.cumsum(y_sorted)
    fp_cum = np.cumsum(1 - y_sorted)
    # indeks terakhir dari setiap nilai probabilitas unik (urutan menurun)
    last_idx = np.r_[np.where(np.diff(p_sorted) != 0)[0], len(p_sorted) - 1]
    thresholds = p_sorted[last_idx]
    tp, fp = tp_cum[last_idx], fp_cum[last_idx]
    fn = y_true.sum() - tp
    costs = cost_fn * fn + cost_fp * fp
    best = int(np.argmin(costs))
    return {"threshold": float(thresholds[best]), "cost": float(costs[best]),
            "tp": int(tp[best]), "fp": int(fp[best]), "fn": int(fn[best])}


def group_report(y_true, y_proba, groups, threshold) -> dict:
    """Metrik per kelompok gender pada threshold keputusan."""
    out = {}
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    for g in sorted(pd.unique(groups)):
        m = np.asarray(groups) == g
        yt, yp, pr = y_true[m], y_pred[m], np.asarray(y_proba)[m]
        pos, neg = yt == 1, yt == 0
        out[str(g)] = {
            "n": int(m.sum()),
            "actual_default_rate": float(yt.mean()),
            "roc_auc": float(roc_auc_score(yt, pr)) if 0 < yt.sum() < len(yt) else None,
            "mean_predicted_proba": float(pr.mean()),
            "approval_rate": float((yp == 0).mean()),
            "flag_rate": float((yp == 1).mean()),
            "tpr_recall": float(yp[pos].mean()) if pos.any() else None,
            "fpr_good_customers_flagged": float(yp[neg].mean()) if neg.any() else None,
            "precision": float(yt[yp == 1].mean()) if (yp == 1).any() else None,
        }
    if {"F", "M"} <= set(out):
        f, mm = out["F"], out["M"]
        out["_gaps_F_minus_M"] = {
            "approval_rate": f["approval_rate"] - mm["approval_rate"],
            "tpr_recall": f["tpr_recall"] - mm["tpr_recall"],
            "fpr_good_customers_flagged": f["fpr_good_customers_flagged"] - mm["fpr_good_customers_flagged"],
        }
        out["_approval_ratio_min_over_max"] = (
            min(f["approval_rate"], mm["approval_rate"]) / max(f["approval_rate"], mm["approval_rate"])
        )
    return out


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    log("Memuat dataset v3 ...")
    df = pd.read_csv(config.PROCESSED_DATA_DIR / "application_train_featured_v3.csv")
    with open(config.PROCESSED_DATA_DIR / "feature_engineering_metadata_v3.json", encoding="utf-8") as f:
        meta_v3 = json.load(f)
    with open(config.HOLDOUT_SPLIT_PATH, encoding="utf-8") as f:
        split = json.load(f)
    with open(config.CV_FOLDS_PATH, encoding="utf-8") as f:
        folds = json.load(f)
    log(f"Dataset: {df.shape[0]:,} baris x {df.shape[1]} kolom")

    old_features = meta_v3["tree_features_v3"]
    features = [c for c in old_features if c != PROTECTED_FEATURE]
    cat_cols, _ = _split_categorical_numeric(features)
    log(f"Fitur: {len(old_features)} -> {len(features)} (tanpa {PROTECTED_FEATURE}); kategorikal: {len(cat_cols)}")

    idx = df.set_index(config.ID_COLUMN)
    dev_df = idx.loc[folds["development_ids"]].reset_index().copy()
    test_df = idx.loc[split["test_ids"]].reset_index().copy()
    fold_arr = np.asarray(folds["fold_assignment"])
    y_dev = dev_df[config.TARGET_COLUMN].to_numpy()
    y_test = test_df[config.TARGET_COLUMN].to_numpy()
    gender_test = test_df[PROTECTED_FEATURE].astype(str).to_numpy()
    gender_dev = dev_df[PROTECTED_FEATURE].astype(str).to_numpy()
    del df, idx

    # ---------------------------------------------------------------- 1. sanity check model lama
    log("Sanity check: reproduksi threshold & metrik holdout model v3 lama ...")
    old_oof = pd.read_csv(OLD_OOF_PATH)
    old_thr_check = cost_optimal_threshold(old_oof["oof_true"], old_oof["oof_proba"])
    log(f"  threshold v3 dari OOF (dihitung ulang): {old_thr_check['threshold']:.4f} (tercatat {OLD_THRESHOLD})")
    old_pipeline = joblib.load(OLD_PIPELINE_PATH)
    old_test_proba = old_pipeline.predict_proba(test_df[old_features])[:, 1]
    old_holdout = evaluate_predictions(y_test, old_test_proba, threshold=OLD_THRESHOLD)
    log(f"  v3 holdout ROC-AUC {old_holdout['roc_auc']:.4f} | PR-AUC {old_holdout['pr_auc']:.4f} "
        f"| P {old_holdout['precision']:.3f} R {old_holdout['recall']:.3f} F1 {old_holdout['f1']:.3f}")

    # ---------------------------------------------------------------- 2. 5-fold CV tanpa gender
    spw = compute_scale_pos_weight(y_dev)
    params = {
        "iterations": 1000, "learning_rate": 0.05, "scale_pos_weight": spw,
        "random_state": config.RANDOM_SEED, "thread_count": -1, "verbose": False,
        "eval_metric": "AUC", "cat_features": cat_cols,
    }
    oof = np.full(len(dev_df), np.nan)
    fold_results = []
    for k in range(folds["n_splits"]):
        tf = time.time()
        tr, va = fold_arr != k, fold_arr == k
        model = CatBoostClassifier(**params)
        model.fit(dev_df.loc[tr, features], y_dev[tr],
                  eval_set=(dev_df.loc[va, features], y_dev[va]),
                  early_stopping_rounds=100, verbose=False)
        oof[va] = model.predict_proba(dev_df.loc[va, features])[:, 1]
        m = evaluate_predictions(y_dev[va], oof[va], threshold=0.5)
        m.update({"fold": k, "best_iteration": int(model.get_best_iteration()),
                  "seconds": round(time.time() - tf, 1)})
        fold_results.append(m)
        log(f"  fold {k}: ROC-AUC {m['roc_auc']:.4f} PR-AUC {m['pr_auc']:.4f} "
            f"best_iter {m['best_iteration']} ({m['seconds']:.0f}s)")

    cv_summary = {
        f"{key}_{stat}": float(fn([r[key] for r in fold_results]))
        for key in ("roc_auc", "pr_auc", "best_iteration")
        for stat, fn in (("mean", np.mean), ("std", np.std))
    }
    log(f"CV ROC-AUC {cv_summary['roc_auc_mean']:.4f} ± {cv_summary['roc_auc_std']:.4f} | "
        f"PR-AUC {cv_summary['pr_auc_mean']:.4f} ± {cv_summary['pr_auc_std']:.4f}")
    pd.DataFrame({"oof_true": y_dev, "oof_proba": oof}).to_csv(OUT_DIR / f"{MODEL_NAME}_oof.csv", index=False)

    thr = cost_optimal_threshold(y_dev, oof)
    new_threshold = round(thr["threshold"], 4)
    log(f"Threshold cost-based baru (FN:FP=5:1, dari OOF): {new_threshold}")

    # ---------------------------------------------------------------- 3. final fit + holdout
    final_params = dict(params, iterations=int(round(cv_summary["best_iteration_mean"])))
    log(f"Retrain final pada {len(dev_df):,} baris development, iterations={final_params['iterations']} ...")
    final_model = CatBoostClassifier(**final_params)
    final_model.fit(dev_df[features], y_dev, verbose=False)
    model_path = OUT_DIR / f"{MODEL_NAME}.cbm"
    final_model.save_model(str(model_path))

    new_test_proba = final_model.predict_proba(test_df[features])[:, 1]
    new_holdout = evaluate_predictions(y_test, new_test_proba, threshold=new_threshold)
    log(f"v4 holdout ROC-AUC {new_holdout['roc_auc']:.4f} | PR-AUC {new_holdout['pr_auc']:.4f} "
        f"| P {new_holdout['precision']:.3f} R {new_holdout['recall']:.3f} F1 {new_holdout['f1']:.3f}")

    # ---------------------------------------------------------------- 4. fairness audit
    fairness = {
        "holdout": {
            "v3_with_gender": group_report(y_test, old_test_proba, gender_test, OLD_THRESHOLD),
            "v4_without_gender": group_report(y_test, new_test_proba, gender_test, new_threshold),
        },
        "oof_development": {
            "v3_with_gender": group_report(old_oof["oof_true"], old_oof["oof_proba"], gender_dev, OLD_THRESHOLD),
            "v4_without_gender": group_report(y_dev, oof, gender_dev, new_threshold),
        },
    }
    for name, rep in fairness["holdout"].items():
        g = rep.get("_gaps_F_minus_M", {})
        log(f"  [{name}] approval F {rep['F']['approval_rate']:.3f} vs M {rep['M']['approval_rate']:.3f} | "
            f"gap TPR {g.get('tpr_recall', float('nan')):+.3f} | gap FPR "
            f"{g.get('fpr_good_customers_flagged', float('nan')):+.3f}")

    importance = (pd.Series(final_model.get_feature_importance(), index=features)
                  .sort_values(ascending=False).head(15).round(3).to_dict())

    # ---------------------------------------------------------------- 5. simpan
    metadata = {
        "model_name": MODEL_NAME,
        "model_file": model_path.name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "excluded_features": [PROTECTED_FEATURE],
        "features": features,
        "cat_features": cat_cols,
        "decision_threshold": new_threshold,
        "threshold_method": "cost-based FN:FP = 5:1 on out-of-fold predictions",
        "params": {k: v for k, v in final_params.items() if k != "cat_features"},
        "cv": cv_summary,
        "holdout": {k: new_holdout[k] for k in ("roc_auc", "pr_auc", "precision", "recall", "f1", "confusion_matrix")},
        "holdout_rows": int(len(y_test)),
        "versions": {"python": platform.python_version(), "catboost": catboost.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    with open(OUT_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    report = {
        "old_threshold_recomputed_from_oof": old_thr_check,
        "v3_with_gender": {"threshold": OLD_THRESHOLD, "holdout": old_holdout},
        "v4_without_gender": {"threshold": new_threshold, "threshold_detail": thr,
                              "cv_folds": fold_results, "cv_summary": cv_summary, "holdout": new_holdout},
        "fairness_by_gender": fairness,
        "top15_feature_importance_v4": importance,
        "runtime_minutes": round((time.time() - t0) / 60, 1),
    }
    with open(OUT_DIR / "comparison_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=float)

    log(f"SELESAI dalam {report['runtime_minutes']} menit. Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
