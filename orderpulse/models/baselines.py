"""Week 2: Tabular Baselines (Linear, Logistic, LightGBM) & Kitchen-Note Embeddings."""

from __future__ import annotations

import json
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error, root_mean_squared_error

from orderpulse.config import get_settings
from orderpulse.features.pipeline import CAT_EMBED_COLS, DENSE_FEATURE_COLS

TEXT_EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def precompute_kitchen_note_embeddings(df: pd.DataFrame) -> np.ndarray:
    """Pre-compute 384-D multilingual MiniLM embeddings for unique kitchen notes (PRD Sec 5.8)."""
    settings = get_settings()
    emb_path = settings.data_processed_dir / "kitchen_note_embeddings.npy"
    unique_notes = sorted(df["kitchen_note"].astype(str).unique().tolist())

    try:
        embedder = SentenceTransformer(TEXT_EMBED_MODEL, local_files_only=True)
    except Exception:
        embedder = SentenceTransformer(TEXT_EMBED_MODEL)

    uniq_vecs = embedder.encode(unique_notes, normalize_embeddings=True).astype(np.float32)
    note_to_idx = {n: i for i, n in enumerate(unique_notes)}
    row_indices = df["kitchen_note"].astype(str).map(note_to_idx).to_numpy(dtype=np.int64)
    all_vecs = uniq_vecs[row_indices]
    np.save(emb_path, all_vecs)
    print(f"[OK] Cached {len(unique_notes)} unique kitchen-note embeddings -> {emb_path} shape={all_vecs.shape}")
    return all_vecs


def run_baselines() -> dict[str, Any]:
    """Train Linear/Logistic and LightGBM baselines on tabular features (without text embeddings)."""
    t0 = time.perf_counter()
    settings = get_settings()
    df = pd.read_parquet(settings.data_processed_dir / "features.parquet")

    # Pre-compute kitchen note embeddings once for OrderPulseNet
    precompute_kitchen_note_embeddings(df)

    # Tabular-only feature set (excludes text-derived hint so baselines represent pure tabular bar)
    tab_dense = [f"{c}_sc" for c in DENSE_FEATURE_COLS if c != "has_delay_note_hint"]
    tab_cats = [f"{c}_idx" for c in CAT_EMBED_COLS]
    tab_cols = tab_dense + tab_cats

    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    te = df[df["split"] == "test"]

    X_tr, X_va, X_te = (
        tr[tab_cols].to_numpy(dtype=np.float32),
        va[tab_cols].to_numpy(dtype=np.float32),
        te[tab_cols].to_numpy(dtype=np.float32),
    )
    y_reg_tr, y_reg_va, y_reg_te = (
        tr["delay_min"].to_numpy(dtype=np.float32),
        va["delay_min"].to_numpy(dtype=np.float32),
        te["delay_min"].to_numpy(dtype=np.float32),
    )
    y_cls_tr, y_cls_va, y_cls_te = (
        tr["sla_breach"].to_numpy(dtype=np.int32),
        va["sla_breach"].to_numpy(dtype=np.int32),
        te["sla_breach"].to_numpy(dtype=np.int32),
    )

    # 1. Linear (Ridge) + Logistic Regression Baseline
    ridge = Ridge(alpha=10.0, random_state=settings.seed).fit(X_tr, y_reg_tr)
    p_reg_lin = ridge.predict(X_te)
    lin_mae = float(mean_absolute_error(y_reg_te, p_reg_lin))
    lin_rmse = float(root_mean_squared_error(y_reg_te, p_reg_lin))

    logreg = LogisticRegression(max_iter=500, class_weight="balanced", random_state=settings.seed)
    logreg.fit(X_tr[:, : len(tab_dense)], y_cls_tr)
    p_cls_log = logreg.predict_proba(X_te[:, : len(tab_dense)])[:, 1]
    log_prauc = float(average_precision_score(y_cls_te, p_cls_log))
    log_f1 = float(f1_score(y_cls_te, (p_cls_log >= 0.5).astype(int)))

    # 2. LightGBM Baseline (Regression + Classification)
    lgb_reg = lgb.LGBMRegressor(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        random_state=settings.seed,
        verbose=-1,
    )
    lgb_reg.fit(X_tr, y_reg_tr, eval_set=[(X_va, y_reg_va)])
    p_reg_lgb = lgb_reg.predict(X_te)
    lgb_mae = float(mean_absolute_error(y_reg_te, p_reg_lgb))
    lgb_rmse = float(root_mean_squared_error(y_reg_te, p_reg_lgb))

    lgb_cls = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=settings.seed,
        verbose=-1,
    )
    lgb_cls.fit(X_tr, y_cls_tr, eval_set=[(X_va, y_cls_va)])
    p_cls_lgb = lgb_cls.predict_proba(X_te)[:, 1]
    lgb_prauc = float(average_precision_score(y_cls_te, p_cls_lgb))
    lgb_f1 = float(f1_score(y_cls_te, (p_cls_lgb >= 0.5).astype(int)))

    metrics = {
        "linear_ridge": {"mae": round(lin_mae, 4), "rmse": round(lin_rmse, 4)},
        "logistic_regression": {"pr_auc": round(log_prauc, 4), "f1": round(log_f1, 4)},
        "lightgbm": {
            "mae": round(lgb_mae, 4),
            "rmse": round(lgb_rmse, 4),
            "pr_auc": round(lgb_prauc, 4),
            "f1": round(lgb_f1, 4),
        },
        "runtime_s": round(time.perf_counter() - t0, 2),
    }

    out_dir = settings.artifacts_dir / "models" / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "baselines.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print(" ORDERPULSE DAY 2 TABULAR BASELINES (TIME-BASED TEST SPLIT)")
    print("=" * 72)
    print(f" Linear (Ridge)   | MAE={lin_mae:.4f} min | RMSE={lin_rmse:.4f} min")
    print(f" Logistic Reg     | PR-AUC={log_prauc:.4f}  | F1={log_f1:.4f}")
    print(f" LightGBM         | MAE={lgb_mae:.4f} min | RMSE={lgb_rmse:.4f} min | PR-AUC={lgb_prauc:.4f} | F1={lgb_f1:.4f}")
    print("=" * 72 + "\n")
    return metrics


if __name__ == "__main__":
    run_baselines()