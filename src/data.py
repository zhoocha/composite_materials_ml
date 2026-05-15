from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from .config import (
    BP_FILENAME,
    INDEX_COL,
    NUP_FILENAME,
    PHYSICAL_RULES_BP,
    PHYSICAL_RULES_NUP,
    TARGET_PROPERTIES,
    TARGET_RATIO,
)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Make spreadsheet columns stable: first unnamed column becomes `index`."""
    df = df.copy()
    df.columns = [str(c).strip() if not pd.isna(c) else "" for c in df.columns]
    first_col = df.columns[0]
    if first_col.lower().startswith("unnamed") or first_col == "":
        df = df.rename(columns={first_col: INDEX_COL})
    elif first_col != INDEX_COL:
        df = df.rename(columns={first_col: INDEX_COL})
    return df


def _to_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Convert all values to numeric; non-convertible cells become NaN."""
    df = df.copy()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _validate_index(df: pd.DataFrame, table_name: str) -> Tuple[pd.DataFrame, List[Dict]]:
    report: List[Dict] = []
    mask = df[INDEX_COL].notna() & (df[INDEX_COL] >= 0) & (df[INDEX_COL] % 1 == 0)
    for i, row in df.loc[~mask].iterrows():
        report.append({"table": table_name, "row": int(i), "index": row.get(INDEX_COL), "reason": "invalid_index"})
    df = df.loc[mask].copy()
    df[INDEX_COL] = df[INDEX_COL].astype(int)

    duplicate_mask = df.duplicated(subset=[INDEX_COL], keep="first")
    for i, row in df.loc[duplicate_mask].iterrows():
        report.append({"table": table_name, "row": int(i), "index": int(row[INDEX_COL]), "reason": "duplicate_index"})
    return df.loc[~duplicate_mask].copy(), report


def _apply_physical_rules(
    df: pd.DataFrame,
    rules: Dict[str, Tuple[float | None, float | None, bool, bool]],
    table_name: str,
) -> Tuple[pd.DataFrame, List[Dict]]:
    """
    Remove physically impossible rows.

    Rule tuple: (lower, upper, lower_inclusive, upper_inclusive).
    None means the bound is absent.
    """
    report: List[Dict] = []
    valid = pd.Series(True, index=df.index)

    for col in df.columns:
        finite = np.isfinite(df[col])
        invalid = ~finite
        for i, row in df.loc[invalid].iterrows():
            report.append({"table": table_name, "row": int(i), "index": int(row[INDEX_COL]) if pd.notna(row[INDEX_COL]) else None, "column": col, "reason": "missing_or_non_finite"})
        valid &= finite

    for col, (lower, upper, lower_inc, upper_inc) in rules.items():
        if col not in df.columns:
            raise ValueError(f"В таблице {table_name} нет обязательной колонки: {col}")
        col_valid = pd.Series(True, index=df.index)
        if lower is not None:
            col_valid &= df[col] >= lower if lower_inc else df[col] > lower
        if upper is not None:
            col_valid &= df[col] <= upper if upper_inc else df[col] < upper
        invalid = ~col_valid
        for i, row in df.loc[invalid].iterrows():
            report.append({"table": table_name, "row": int(i), "index": int(row[INDEX_COL]), "column": col, "value": float(row[col]), "reason": "physical_rule_violation"})
        valid &= col_valid

    return df.loc[valid].copy(), report


def load_raw_tables(data_dir: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    bp = pd.read_excel(data_dir / BP_FILENAME)
    nup = pd.read_excel(data_dir / NUP_FILENAME)
    return _to_numeric_frame(_normalize_columns(bp)), _to_numeric_frame(_normalize_columns(nup))


def clean_tables(bp: pd.DataFrame, nup: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    report: Dict[str, object] = {
        "raw_rows_without_header": {"X_bp": int(len(bp)), "X_nup": int(len(nup))},
        "dropped_as_invalid": [],
        "dropped_because_not_in_inner_merge_pair": [],
        "rules": {
            "common": [
                "all cells must be numeric and finite",
                "index must be a non-negative integer",
                "duplicate index values are removed",
                "processed paired tables keep only indices present in both cleaned sources",
            ],
            "X_bp": ["all material properties must be positive", "epoxy groups percentage must be in (0, 100]"],
            "X_nup": ["angle in [0, 90], stitch step > 0, stitch density > 0"],
        },
    }

    bp, idx_report = _validate_index(bp, "X_bp")
    report["dropped_as_invalid"].extend(idx_report)
    nup, idx_report = _validate_index(nup, "X_nup")
    report["dropped_as_invalid"].extend(idx_report)

    bp, phys_report = _apply_physical_rules(bp, PHYSICAL_RULES_BP, "X_bp")
    report["dropped_as_invalid"].extend(phys_report)
    nup, phys_report = _apply_physical_rules(nup, PHYSICAL_RULES_NUP, "X_nup")
    report["dropped_as_invalid"].extend(phys_report)

    common_idx = sorted(set(bp[INDEX_COL]) & set(nup[INDEX_COL]))
    bp_only = sorted(set(bp[INDEX_COL]) - set(common_idx))
    nup_only = sorted(set(nup[INDEX_COL]) - set(common_idx))
    report["dropped_because_not_in_inner_merge_pair"].extend(
        [{"table": "X_bp", "index": int(i), "reason": "missing_matching_valid_row_in_X_nup"} for i in bp_only]
    )
    report["dropped_because_not_in_inner_merge_pair"].extend(
        [{"table": "X_nup", "index": int(i), "reason": "missing_matching_valid_row_in_X_bp"} for i in nup_only]
    )

    bp = bp.loc[bp[INDEX_COL].isin(common_idx)].sort_values(INDEX_COL).reset_index(drop=True)
    nup = nup.loc[nup[INDEX_COL].isin(common_idx)].sort_values(INDEX_COL).reset_index(drop=True)
    report["processed_rows_without_header"] = {"X_bp": int(len(bp)), "X_nup": int(len(nup))}
    report["rows_after_inner_merge"] = int(len(common_idx))
    return bp, nup, report


def prepare_processed_data(raw_dir: str | Path, processed_dir: str | Path, report_path: str | Path | None = None) -> Dict:
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    bp, nup = load_raw_tables(raw_dir)
    bp, nup, report = clean_tables(bp, nup)
    bp.to_excel(processed_dir / BP_FILENAME, index=False)
    nup.to_excel(processed_dir / NUP_FILENAME, index=False)
    if report_path is not None:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def load_processed_tables(data_dir: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    bp = pd.read_excel(data_dir / BP_FILENAME)
    nup = pd.read_excel(data_dir / NUP_FILENAME)
    return _to_numeric_frame(_normalize_columns(bp)), _to_numeric_frame(_normalize_columns(nup))


def make_dataset(data_dir: str | Path) -> pd.DataFrame:
    """Load two cleaned source tables and INNER-merge them by index, as required."""
    bp, nup = load_processed_tables(data_dir)
    if INDEX_COL not in bp.columns or INDEX_COL not in nup.columns:
        raise ValueError("В обеих таблицах должен быть индексный столбец.")
    bp[INDEX_COL] = bp[INDEX_COL].astype(int)
    nup[INDEX_COL] = nup[INDEX_COL].astype(int)
    df = bp.merge(nup, on=INDEX_COL, how="inner", validate="one_to_one")
    df = df.sort_values(INDEX_COL).reset_index(drop=True)

    missing_targets = [c for c in TARGET_PROPERTIES + [TARGET_RATIO] if c not in df.columns]
    if missing_targets:
        raise ValueError(f"В объединённом датасете не найдены целевые признаки: {missing_targets}")
    return df


def get_property_features(df: pd.DataFrame) -> List[str]:
    excluded = set([INDEX_COL] + TARGET_PROPERTIES)
    return [c for c in df.columns if c not in excluded]


def get_ratio_features(df: pd.DataFrame) -> List[str]:
    """
    Features for inverse-design task: desired final properties may be given by the engineer,
    then the neural net estimates matrix/filler ratio.
    """
    excluded = {INDEX_COL, TARGET_RATIO}
    return [c for c in df.columns if c not in excluded]
