from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from src.config import ARTIFACTS_DIR
from src.predictor import CompositeMaterialPredictor


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def interactive_payload(features: list[str], sample: Dict[str, Any]) -> Dict[str, float]:
    print("Введите значения признаков. Enter = оставить примерное значение.")
    payload = {}
    for feature in features:
        default = sample.get(feature, 0.0)
        raw = input(f"{feature} [{default}]: ").strip()
        payload[feature] = float(default if raw == "" else raw.replace(",", "."))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Composite material prediction app")
    parser.add_argument(
        "--mode",
        choices=["properties", "ratio"],
        default="properties",
        help="properties: predict tensile modulus and strength; ratio: recommend matrix/filler ratio",
    )
    parser.add_argument("--input", type=Path, default=None, help="Path to JSON with input features")
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args()

    predictor = CompositeMaterialPredictor(args.artifacts_dir)
    if args.mode == "properties":
        sample_path = args.artifacts_dir / "sample_properties_input.json"
        features = predictor.schema["property_features"]
    else:
        sample_path = args.artifacts_dir / "sample_ratio_input.json"
        features = predictor.schema["ratio_features"]

    sample = load_json(sample_path)
    payload = load_json(args.input) if args.input else interactive_payload(features, sample)
    result = predictor.predict_properties(payload) if args.mode == "properties" else predictor.recommend_ratio(payload)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
