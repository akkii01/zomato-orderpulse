"""ModelRegistry: Save, Load & Promote Versioned OrderPulseNet Artifacts (PRD Sec 6.1)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import torch

from orderpulse.config import get_settings
from orderpulse.features.pipeline import FeaturePipeline
from orderpulse.models.network import OrderPulseNet


class _SafeUnpickler(pickle.Unpickler):
    """Resolves FeaturePipeline even when pickled from __main__."""

    def find_class(self, module: str, name: str) -> Any:
        if name == "FeaturePipeline":
            return FeaturePipeline
        return super().find_class(module, name)


class ModelRegistry:
    """Manages versioned OrderPulseNet checkpoints, calibration T, and encoders."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or (get_settings().artifacts_dir / "models")

    def promote(self, version: str) -> Path:
        """Mark a version as the active production model."""
        pointer = self.base_dir / "active_version.json"
        pointer.write_text(json.dumps({"active_version": version}, indent=2), encoding="utf-8")
        return pointer

    def active_version(self) -> str:
        pointer = self.base_dir / "active_version.json"
        if pointer.exists():
            return str(json.loads(pointer.read_text(encoding="utf-8"))["active_version"])
        return "v1"

    def load(
        self, version: str | None = None
    ) -> tuple[OrderPulseNet, dict[str, Any], float, Any]:
        """Return (model_eval, config_dict, temperature, feature_pipeline)."""
        ver = version or self.active_version()
        v_dir = self.base_dir / ver
        cfg = json.loads((v_dir / "config.json").read_text(encoding="utf-8"))
        model = OrderPulseNet(
            cat_cardinalities=[int(c) for c in cfg["cat_cardinalities"]],
            dense_dim=int(cfg["dense_dim"]),
            text_dim=int(cfg["text_dim"]),
        )
        model.load_state_dict(
            torch.load(v_dir / "model.pt", map_location="cpu", weights_only=True)
        )
        model.eval()
        cal_path = v_dir / "calibration.json"
        temp = (
            float(json.loads(cal_path.read_text(encoding="utf-8"))["temperature"])
            if cal_path.exists()
            else 1.0
        )
        with open(self.base_dir / "encoders.pkl", "rb") as f:
            pipe = _SafeUnpickler(f).load()
        return model, cfg, temp, pipe