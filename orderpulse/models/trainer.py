"""Trainer, EarlyStopping & Checkpointer for OrderPulseNet (PRD Sec 5.3, 5.4 & Week 2)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    root_mean_squared_error,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from orderpulse.config import get_settings
from orderpulse.features.pipeline import CAT_EMBED_COLS, DENSE_FEATURE_COLS
from orderpulse.models.dataset import OrderDataset
from orderpulse.models.network import OrderPulseNet


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


class Checkpointer:
    """Atomic PyTorch checkpoint writer (temp -> fsync -> os.replace)."""

    @staticmethod
    def save(state_dict: dict[str, Any], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            torch.save(state_dict, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)


class Trainer:
    """Multi-task Trainer: Huber delay regression + weighted BCE SLA-breach classification."""

    def __init__(
        self,
        huber_delta: float = 5.0,
        lam_reg: float = 1.0,
        lam_cls: float = 5.0,
        lr: float = 2e-3,
        epochs: int = 16,
        batch_size: int = 256,
    ) -> None:
        self.huber_delta = huber_delta
        self.lam_reg = lam_reg
        self.lam_cls = lam_cls
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size

    def _evaluate(
        self,
        model: OrderPulseNet,
        loader: DataLoader[dict[str, torch.Tensor]],
        reg_crit: nn.Module,
        cls_crit: nn.Module,
        device: torch.device,
    ) -> dict[str, Any]:
        model.eval()
        loss_sum, n_b = 0.0, 0
        preds_reg, trues_reg = [], []
        logits_cls, trues_cls = [], []
        with torch.inference_mode():
            for b in loader:
                cats, dense, text = b["cats"].to(device), b["dense"].to(device), b["text"].to(device)
                yr, yc = b["y_reg"].to(device), b["y_cls"].to(device)
                pr, lc = model(cats, dense, text)
                loss = self.lam_reg * reg_crit(pr, yr) + self.lam_cls * cls_crit(lc, yc)
                loss_sum += float(loss.item())
                n_b += 1
                preds_reg.append(pr.cpu().numpy())
                trues_reg.append(yr.cpu().numpy())
                logits_cls.append(lc.cpu().numpy())
                trues_cls.append(yc.cpu().numpy())

        p_reg = np.concatenate(preds_reg)
        y_reg = np.concatenate(trues_reg)
        l_cls = np.concatenate(logits_cls)
        y_cls = np.concatenate(trues_cls)
        probs = 1.0 / (1.0 + np.exp(-np.clip(l_cls, -20.0, 20.0)))

        return {
            "loss": round(loss_sum / max(n_b, 1), 4),
            "mae": round(float(mean_absolute_error(y_reg, p_reg)), 4),
            "rmse": round(float(root_mean_squared_error(y_reg, p_reg)), 4),
            "pr_auc": round(float(average_precision_score(y_cls, probs)), 4),
            "f1": round(float(f1_score(y_cls, (probs >= 0.5).astype(int))), 4),
            "p_reg": p_reg,
            "y_reg": y_reg,
            "logits": l_cls,
            "y_cls": y_cls,
        }

    def run(self, version: str = "v1") -> dict[str, Any]:
        t0 = time.perf_counter()
        settings = get_settings()
        torch.manual_seed(settings.seed)
        np.random.seed(settings.seed)

        df = pd.read_parquet(settings.data_processed_dir / "features.parquet")
        text_embs = np.load(settings.data_processed_dir / "kitchen_note_embeddings.npy")

        tr_mask = (df["split"] == "train").to_numpy()
        va_mask = (df["split"] == "val").to_numpy()
        te_mask = (df["split"] == "test").to_numpy()

        tr_ds = OrderDataset(df[tr_mask], text_embs[tr_mask])
        va_ds = OrderDataset(df[va_mask], text_embs[va_mask])
        te_ds = OrderDataset(df[te_mask], text_embs[te_mask])

        tr_loader = DataLoader(tr_ds, batch_size=self.batch_size, shuffle=True)
        va_loader = DataLoader(va_ds, batch_size=512, shuffle=False)
        te_loader = DataLoader(te_ds, batch_size=512, shuffle=False)

        # Cardinalities from max index in train split
        cat_cards = [int(df.loc[tr_mask, f"{c}_idx"].max()) for c in CAT_EMBED_COLS]
        device = torch.device("cpu")
        model = OrderPulseNet(
            cat_cardinalities=cat_cards,
            dense_dim=len(DENSE_FEATURE_COLS),
            text_dim=int(text_embs.shape[1]),
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())

        # Weighted BCE pos_weight = N_neg / N_pos (PRD Sec 5.4)
        n_pos = float(df.loc[tr_mask, "sla_breach"].sum())
        n_neg = float(tr_mask.sum() - n_pos)
        pos_w = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32, device=device)

        reg_crit = nn.HuberLoss(delta=self.huber_delta)
        cls_crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        es = EarlyStopping(patience=5)

        best_state = copy.deepcopy(model.state_dict())
        best_val_loss = float("inf")
        history: list[dict[str, float]] = []

        print(f"[INFO] Training OrderPulseNet ({n_params:,} params, Huber delta={self.huber_delta}) on {device}...")
        for ep in range(1, self.epochs + 1):
            model.train()
            tr_loss_sum, n_b = 0.0, 0
            for b in tr_loader:
                cats, dense, text = b["cats"].to(device), b["dense"].to(device), b["text"].to(device)
                yr, yc = b["y_reg"].to(device), b["y_cls"].to(device)
                opt.zero_grad()
                pr, lc = model(cats, dense, text)
                loss = self.lam_reg * reg_crit(pr, yr) + self.lam_cls * cls_crit(lc, yc)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tr_loss_sum += float(loss.item())
                n_b += 1
            sched.step()

            vm = self._evaluate(model, va_loader, reg_crit, cls_crit, device)
            history.append(
                {
                    "epoch": float(ep),
                    "train_loss": round(tr_loss_sum / max(n_b, 1), 4),
                    "val_loss": vm["loss"],
                    "val_mae": vm["mae"],
                    "val_pr_auc": vm["pr_auc"],
                }
            )
            if ep in (1, 5, 10, self.epochs) or vm["loss"] < best_val_loss:
                print(
                    f"  Epoch {ep:02d}/{self.epochs} | TrainLoss={history[-1]['train_loss']:.4f} | "
                    f"ValLoss={vm['loss']:.4f} | ValMAE={vm['mae']:.4f} | ValPR-AUC={vm['pr_auc']:.4f}"
                )
            if vm["loss"] < best_val_loss:
                best_val_loss = vm["loss"]
                best_state = copy.deepcopy(model.state_dict())
            if es.step(vm["loss"]):
                print(f"  [EarlyStopping] Stopped at epoch {ep} (best ValLoss={best_val_loss:.4f})")
                break

        model.load_state_dict(best_state)
        val_best = self._evaluate(model, va_loader, reg_crit, cls_crit, device)
        te_best = self._evaluate(model, te_loader, reg_crit, cls_crit, device)

        m_dir = settings.artifacts_dir / "models" / version
        Checkpointer.save(best_state, m_dir / "model.pt")
        (m_dir / "config.json").write_text(
            json.dumps(
                {
                    "cat_cardinalities": cat_cards,
                    "dense_dim": len(DENSE_FEATURE_COLS),
                    "text_dim": int(text_embs.shape[1]),
                    "huber_delta": self.huber_delta,
                    "n_params": n_params,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        np.savez(
            m_dir / "val_test_preds.npz",
            val_logits=val_best["logits"],
            val_y_cls=val_best["y_cls"],
            val_p_reg=val_best["p_reg"],
            val_y_reg=val_best["y_reg"],
            test_logits=te_best["logits"],
            test_y_cls=te_best["y_cls"],
            test_p_reg=te_best["p_reg"],
            test_y_reg=te_best["y_reg"],
        )
        summary = {
            "version": version,
            "n_params": n_params,
            "huber_delta": self.huber_delta,
            "test_mae": te_best["mae"],
            "test_rmse": te_best["rmse"],
            "test_pr_auc": te_best["pr_auc"],
            "test_f1": te_best["f1"],
            "train_time_s": round(time.perf_counter() - t0, 2),
        }
        (m_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (m_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        print("\n" + "=" * 72)
        print(" ORDERPULSE DAY 2 ORDERPULSENET HELD-OUT TEST METRICS")
        print("=" * 72)
        for k, v in summary.items():
            print(f"  {k:<18}: {v}")
        print("=" * 72 + "\n")
        return summary


if __name__ == "__main__":
    Trainer(huber_delta=5.0, epochs=16).run(version="v1")