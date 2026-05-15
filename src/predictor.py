from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd


class CompositeMaterialPredictor:
    """Wrapper around saved models and feature schema."""

    def __init__(self, artifacts_dir: str | Path = "artifacts") -> None:
        self.artifacts_dir = Path(artifacts_dir)
        with open(self.artifacts_dir / "feature_schema.json", "r", encoding="utf-8") as f:
            self.schema = json.load(f)
        self.property_model = joblib.load(self.artifacts_dir / "property_model.joblib")
        self.ratio_model = joblib.load(self.artifacts_dir / "ratio_nn_model.joblib")

    @staticmethod
    def _frame_from_payload(payload: Dict[str, Any], features: list[str]) -> pd.DataFrame:
        missing = [f for f in features if f not in payload]
        if missing:
            raise ValueError(f"Не хватает входных признаков: {missing}")
        data = {}
        for feature in features:
            try:
                data[feature] = float(payload[feature])
            except Exception as exc:
                raise ValueError(f"Признак `{feature}` должен быть числом, получено: {payload[feature]!r}") from exc
        return pd.DataFrame([data], columns=features)

    def predict_properties(self, payload: Dict[str, Any]) -> Dict[str, float]:
        features = self.schema["property_features"]
        targets = self.schema["property_targets"]
        x = self._frame_from_payload(payload, features)
        pred = self.property_model.predict(x)[0]
        return {targets[i]: float(pred[i]) for i in range(len(targets))}

    def recommend_ratio(self, payload: Dict[str, Any]) -> Dict[str, float]:
        features = self.schema["ratio_features"]
        target = self.schema["ratio_target"]
        x = self._frame_from_payload(payload, features)
        pred = self.ratio_model.predict(x)[0]
        return {target: float(pred)}
