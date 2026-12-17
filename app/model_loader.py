"""Model artifact and release metadata loader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np


@dataclass
class LoadedModel:
    pipeline: Any
    classes: list[str]
    manifest: dict[str, Any]

    def predict(self, cleaned_text: str, confidence_threshold: float) -> dict[str, Any]:
        probs = self.pipeline.predict_proba([cleaned_text])[0]
        best_idx = int(np.argmax(probs))
        category = self.classes[best_idx]
        confidence = round(float(probs[best_idx]), 4)
        probabilities = {cls: round(float(p), 4) for cls, p in zip(self.classes, probs)}
        return {
            "category": category,
            "confidence": confidence,
            "needs_human_review": confidence < confidence_threshold,
            "probabilities": probabilities,
        }


def load_model_bundle(model_path: Path, manifest_path: Path) -> LoadedModel:
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found at {model_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Release manifest not found at {manifest_path}")

    pipeline = joblib.load(model_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    classes = [str(c) for c in pipeline.classes_]
    return LoadedModel(pipeline=pipeline, classes=classes, manifest=manifest)
