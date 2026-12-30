"""PyTorch OrderDataset returning categorical, dense, text & multi-task targets (PRD Sec 7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from orderpulse.features.pipeline import CAT_EMBED_COLS, DENSE_FEATURE_COLS


class OrderDataset(Dataset[dict[str, torch.Tensor]]):
    """Multi-input PyTorch Dataset for OrderPulseNet."""

    def __init__(self, df: pd.DataFrame, text_embs: np.ndarray) -> None:
        cat_cols = [f"{c}_idx" for c in CAT_EMBED_COLS]
        dense_cols = [f"{c}_sc" for c in DENSE_FEATURE_COLS]
        self.cats = torch.from_numpy(df[cat_cols].to_numpy(dtype=np.int64, copy=True))
        self.dense = torch.from_numpy(df[dense_cols].to_numpy(dtype=np.float32, copy=True))
        self.text = torch.from_numpy(np.asarray(text_embs, dtype=np.float32).copy())
        self.y_reg = torch.from_numpy(df["delay_min"].to_numpy(dtype=np.float32, copy=True))
        self.y_cls = torch.from_numpy(df["sla_breach"].to_numpy(dtype=np.float32, copy=True))

    def __len__(self) -> int:
        return self.cats.size(0)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "cats": self.cats[idx],
            "dense": self.dense[idx],
            "text": self.text[idx],
            "y_reg": self.y_reg[idx],
            "y_cls": self.y_cls[idx],
        }