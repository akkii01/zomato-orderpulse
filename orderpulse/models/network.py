"""OrderPulseNet: Multi-Input Multi-Task PyTorch Network (PRD Section 5.8)."""

from __future__ import annotations

import torch
import torch.nn as nn


class OrderPulseNet(nn.Module):
    """Entity embeddings + dense BatchNorm1d + 384-D text projection -> delay_min & breach_logit."""

    def __init__(
        self,
        cat_cardinalities: list[int],
        dense_dim: int,
        text_dim: int = 384,
        text_proj_dim: int = 32,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList()
        emb_total = 0
        for card in cat_cardinalities:
            # PRD Sec 5.8 rule of thumb: min(50, (cardinality + 1) // 2), max 24 for compact CPU speed
            dim = max(4, min(24, (card + 1) // 2))
            self.embeddings.append(nn.Embedding(card + 1, dim, padding_idx=0))
            emb_total += dim

        self.dense_bn = nn.BatchNorm1d(dense_dim)
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, text_proj_dim),
            nn.ReLU(inplace=True),
        )

        in_dim = emb_total + dense_dim + text_proj_dim
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
        )
        self.head_reg = nn.Linear(128, 1)
        self.head_cls = nn.Linear(128, 1)

    def forward(
        self, cats: torch.Tensor, dense: torch.Tensor, text: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embs = [emb(cats[:, i]) for i, emb in enumerate(self.embeddings)]
        d_feat = self.dense_bn(dense)
        t_feat = self.text_proj(text)
        fused = torch.cat(embs + [d_feat, t_feat], dim=-1)
        h = self.trunk(fused)
        delay_pred = self.head_reg(h).squeeze(-1)
        breach_logit = self.head_cls(h).squeeze(-1)
        return delay_pred, breach_logit