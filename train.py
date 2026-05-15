from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ARTIFACTS_DIR, PROCESSED_DATA_DIR, RANDOM_STATE, REPORTS_DIR, TEST_SIZE, TARGET_PROPERTIES, TARGET_RATIO
from src.data import get_property_features, get_ratio_features, make_dataset
from src.metrics import regression_metrics
from src.modeling import property_model_candidates, ratio_neural_network


def _json_default(obj: Any):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    try:
        return float(obj)
    except Exception:
        return str(obj)


def train(data_dir: Path, out_dir: Path, reports_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = make_dataset(data_dir)
    df.to_csv(out_dir / "merged_dataset.csv", index=False, encoding="utf-8-sig")

    property_features = get_property_features(df)
    ratio_features = get_ratio_features(df)

    x_prop = df[property_features]
    y_prop = df[TARGET_PROPERTIES]
    x_train, x_test, y_train, y_test = train_test_split(x_prop, y_prop, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    candidate_metrics: Dict[str, Any] = {}
    best_name = None
    best_model = None
    best_score = -10**9

    for name, model in property_model_candidates().items():
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        metrics = regression_metrics(y_test, prediction, TARGET_PROPERTIES)
        candidate_metrics[name] = metrics
        score = metrics.get("r2_avg", -10**9)
        if score > best_score:
            best_score = score
            best_name = name
            best_model = model

    if best_model is None:
        raise RuntimeError("Не удалось обучить ни одну модель.")

    # Refit selected model on all available data for production inference.
    best_model.fit(x_prop, y_prop)
    joblib.dump(best_model, out_dir / "property_model.joblib")

    # Task 2: neural network for matrix/filler ratio recommendation.
    x_ratio = df[ratio_features]
    y_ratio = df[TARGET_RATIO]
    xr_train, xr_test, yr_train, yr_test = train_test_split(x_ratio, y_ratio, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    ratio_model = ratio_neural_network()
    ratio_model.fit(xr_train, yr_train)
    ratio_prediction = ratio_model.predict(xr_test)
    ratio_metrics = regression_metrics(yr_test, ratio_prediction, [TARGET_RATIO])
    ratio_model.fit(x_ratio, y_ratio)
    joblib.dump(ratio_model, out_dir / "ratio_nn_model.joblib")

    feature_schema = {
        "property_features": property_features,
        "property_targets": TARGET_PROPERTIES,
        "ratio_features": ratio_features,
        "ratio_target": TARGET_RATIO,
        "data_merge": "INNER merge by index",
        "rows_after_inner_merge": int(df.shape[0]),
        "columns_after_inner_merge": int(df.shape[1]),
    }
    with open(out_dir / "feature_schema.json", "w", encoding="utf-8") as f:
        json.dump(feature_schema, f, ensure_ascii=False, indent=2)

    sample_property = df[property_features].iloc[0].to_dict()
    sample_ratio = df[ratio_features].iloc[0].to_dict()
    with open(out_dir / "sample_properties_input.json", "w", encoding="utf-8") as f:
        json.dump(sample_property, f, ensure_ascii=False, indent=2, default=_json_default)
    with open(out_dir / "sample_ratio_input.json", "w", encoding="utf-8") as f:
        json.dump(sample_ratio, f, ensure_ascii=False, indent=2, default=_json_default)

    metrics_bundle = {
        "best_property_model": best_name,
        "property_model_candidates": candidate_metrics,
        "ratio_neural_network": ratio_metrics,
        "dataset": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "property_features_count": len(property_features),
            "ratio_features_count": len(ratio_features),
        },
        "note": (
            "R2 около нуля или ниже нуля означает слабую статистическую связь на holdout-выборке. "
            "Это не ошибка кода и не повод рисовать красивые, но фальшивые цифры. "
            "Для промышленного применения нужны дополнительные эксперименты, физически осмысленные признаки и контроль качества измерений."
        ),
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_bundle, f, ensure_ascii=False, indent=2)
    with open(reports_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics_bundle, f, ensure_ascii=False, indent=2)
    return metrics_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train composite material prediction models.")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR, help="Directory with cleaned X_bp.xlsx and X_nup.xlsx")
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR, help="Directory for trained artifacts")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR, help="Directory for reports")
    args = parser.parse_args()
    metrics = train(args.data_dir, args.out_dir, args.reports_dir)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
