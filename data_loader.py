# data_loader.py
# CSV/XLSX ingestion, dtype inference, and lightweight profiling.
# Works with the app.py you already have.

from __future__ import annotations

import io
import math
from typing import Dict, Optional, Any, List, Tuple

import numpy as np
import pandas as pd


# =========================
# Ingestion
# =========================
def load_file(
    file_bytes: bytes,
    filename: str,
    sheet: Optional[str] = None,
    prefer_pyarrow: bool = True,
    sample_rows_for_inference: int = 5000,
) -> Dict[str, pd.DataFrame]:
    """
    Load a CSV or Excel file into one or multiple DataFrames.

    Returns:
        Dict[sheet_name, DataFrame]
        - For CSV: {"data": df}
        - For Excel: {sheet_name: df, ...} (optionally filtered by `sheet`)

    Notes:
        - Attempts fast parsing (pyarrow) for CSV if available and requested.
        - Applies a two-pass dtype inference: sampling -> full parse casts.
    """
    name_lower = (filename or "").lower()

    if name_lower.endswith(".csv"):
        # First pass: read a small sample to infer dtypes
        sample_df = _read_csv(
            file_bytes,
            nrows=sample_rows_for_inference,
            prefer_pyarrow=prefer_pyarrow,
        )
        inferred = infer_target_dtypes(sample_df)

        # Second pass: read full CSV and cast to inferred dtypes
        df = _read_csv(
            file_bytes,
            dtype=_pandas_strict_dtypes(inferred),
            prefer_pyarrow=prefer_pyarrow,
            # Parse dates separately to avoid conflicts with dtype
            parse_dates=[c for c, t in inferred.items() if t == "datetime64[ns]"],
        )
        # Ensure categorical casting after full read
        df = _apply_post_casts(df, inferred)
        return {"data": df}

    if name_lower.endswith(".xlsx") or name_lower.endswith(".xls"):
        xls = pd.ExcelFile(io.BytesIO(file_bytes))
        sheets_to_load = [sheet] if sheet else xls.sheet_names
        dfs: Dict[str, pd.DataFrame] = {}
        for s in sheets_to_load:
            # Excel: read directly, then infer + cast once
            tmp = xls.parse(s)
            inferred = infer_target_dtypes(tmp)
            tmp = _apply_datetime_parsing(tmp, inferred)
            tmp = _apply_post_casts(tmp, inferred)
            dfs[s] = tmp
        return dfs

    # Fallback: try CSV parser
    df = _read_csv(file_bytes, prefer_pyarrow=prefer_pyarrow)
    inferred = infer_target_dtypes(df.head(sample_rows_for_inference))
    df = _apply_datetime_parsing(df, inferred)
    df = _apply_post_casts(df, inferred)
    return {"data": df}


def _read_csv(
    file_bytes: bytes,
    nrows: Optional[int] = None,
    dtype: Optional[Dict[str, Any]] = None,
    prefer_pyarrow: bool = True,
    parse_dates: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Thin wrapper around pandas.read_csv with sensible defaults."""
    kwargs: Dict[str, Any] = {
        "low_memory": False,
        "encoding": "utf-8",
        "on_bad_lines": "skip",
    }
    if nrows is not None:
        kwargs["nrows"] = nrows
    if dtype is not None:
        kwargs["dtype"] = dtype
    if parse_dates:
        kwargs["parse_dates"] = parse_dates

    # Use pyarrow engine if available and requested (often faster/more robust)
    if prefer_pyarrow:
        try:
            kwargs["engine"] = "pyarrow"
        except Exception:
            pass  # Older pandas may not support this kw; ignore.

    return pd.read_csv(io.BytesIO(file_bytes), **kwargs)


# =========================
# Dtype inference
# =========================
def infer_target_dtypes(df: pd.DataFrame) -> Dict[str, str]:
    """
    Infer target dtypes for each column using a small sample.
    Returns: mapping {column_name: dtype_str}
        dtype_str in {"int64","float64","string","category","datetime64[ns]"}
    """
    inferred: Dict[str, str] = {}

    # Use pandas' initial inference as a baseline
    for col in df.columns:
        s = df[col]
        # If already a numeric dtype
        if pd.api.types.is_integer_dtype(s):
            inferred[col] = "int64"
            continue
        if pd.api.types.is_float_dtype(s):
            inferred[col] = "float64"
            continue
        if pd.api.types.is_bool_dtype(s):
            # Keep as categorical/bool -> use category to compress & be display-friendly
            inferred[col] = "category"
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            inferred[col] = "datetime64[ns]"
            continue

        # Try to parse as datetime
        if _looks_like_datetime(s):
            inferred[col] = "datetime64[ns]"
            continue

        # Try to coerce numeric (int/float)
        numeric_kind = _numeric_feel(s)
        if numeric_kind == "int":
            inferred[col] = "int64"
            continue
        if numeric_kind == "float":
            inferred[col] = "float64"
            continue

        # Otherwise text-like → decide between string vs category
        inferred[col] = _string_or_category(s)

    return inferred


def _looks_like_datetime(s: pd.Series, thresh: float = 0.75) -> bool:
    """Heuristically decide if a string series is a datetime."""
    if s.empty:
        return False
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    # sample non-null values
    sample = s.dropna().astype(str).head(200)
    if sample.empty:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", dayfirst=_maybe_dayfirst(sample))
    ratio = parsed.notna().mean()
    return ratio >= thresh


def _maybe_dayfirst(sample: pd.Series) -> bool:
    """
    Try to guess if date format is day-first by looking for patterns like 31/01/2024.
    Very lightweight heuristic; safe if pandas falls back.
    """
    try:
        # If many slashed formats have DD/MM/YY patterns, mark dayfirst
        slashed = sample[sample.str.contains(r"/", regex=True)]
        hits = slashed.str.contains(r"\b([12][0-9]|3[01]|0?[1-9])/[01]?[0-9]/\d{2,4}\b", regex=True).mean()
        return bool(hits >= 0.5)
    except Exception:
        return False


def _numeric_feel(s: pd.Series, thresh: float = 0.85) -> Optional[str]:
    """
    Return "int", "float", or None based on how the column's values look.
    """
    sample = s.dropna().astype(str).head(500)
    if sample.empty:
        return None
    # If any decimal points exist, prefer float
    decimals = sample.str.contains(r"[.,]\d+$", regex=True).mean()
    digits = sample.str.fullmatch(r"[-+]?\d+", na=False).mean()
    floats = sample.str.fullmatch(r"[-+]?\d*([.,]\d+)?", na=False).mean()

    # If many with decimal → float
    if decimals >= 0.2 or floats >= thresh:
        return "float"
    if digits >= thresh:
        return "int"
    return None


def _string_or_category(s: pd.Series, max_unique_ratio: float = 0.5, max_unique_abs: int = 200) -> str:
    """
    Decide between 'string' and 'category' for a text-like column.
    If unique ratio is low or absolute unique count is reasonable → category, else string.
    """
    n = len(s)
    if n == 0:
        return "string"
    nunique = s.nunique(dropna=True)
    unique_ratio = nunique / max(n, 1)
    if unique_ratio <= max_unique_ratio and nunique <= max_unique_abs:
        return "category"
    return "string"


def _pandas_strict_dtypes(inferred: Dict[str, str]) -> Dict[str, Any]:
    """
    Translate our inferred types to pandas dtype arguments for read_csv (non-datetime only).
    """
    out: Dict[str, Any] = {}
    for c, t in inferred.items():
        if t == "datetime64[ns]":
            continue  # handled via parse_dates
        if t == "int64":
            # Use Int64 (nullable) to avoid failures on missing values
            out[c] = "Int64"
        elif t == "float64":
            out[c] = "float64"
        elif t == "category":
            out[c] = "category"
        else:
            out[c] = "string"
    return out


def _apply_datetime_parsing(df: pd.DataFrame, inferred: Dict[str, str]) -> pd.DataFrame:
    """
    Apply datetime parsing post-read for columns flagged as datetimes.
    """
    for c, t in inferred.items():
        if t == "datetime64[ns]" and c in df.columns and not pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = pd.to_datetime(df[c], errors="coerce", dayfirst=_maybe_dayfirst(df[c].dropna().astype(str).head(200)))
    return df


def _apply_post_casts(df: pd.DataFrame, inferred: Dict[str, str]) -> pd.DataFrame:
    """
    Finalize categorical and string types after full file load.
    """
    for c, t in inferred.items():
        if c not in df.columns:
            continue
        if t == "category" and not pd.api.types.is_categorical_dtype(df[c]):
            try:
                df[c] = df[c].astype("category")
            except Exception:
                df[c] = df[c].astype("string")
        elif t == "string" and not pd.api.types.is_string_dtype(df[c]):
            df[c] = df[c].astype("string")
        elif t == "int64" and not pd.api.types.is_integer_dtype(df[c]):
            # Make nullable Int64 to safely hold NaNs
            try:
                df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
            except Exception:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        elif t == "float64" and not pd.api.types.is_float_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# =========================
# Profiling
# =========================
def profile_dataframe(
    df: pd.DataFrame,
    max_distinct_preview: int = 20,
    compute_correlations: bool = False,
) -> Dict[str, Any]:
    """
    Lightweight profiling used by app.py

    Returns dict with keys:
        rows, cols,
        columns: List[{"name": str, "dtype": str}],
        samples: List[dict],
        null_pct: {col: float},
        stats: {
            "numeric": {col: {min,max,mean,median,std}},
            "categorical": {col: {distinct_count, top_values: [(val,count),...]}}
        }
        (optional) correlations: { method: corr_matrix_as_dict }
    """
    profile: Dict[str, Any] = {
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "columns": [],
        "samples": df.head(5).to_dict(orient="records"),
        "null_pct": {},
        "stats": {"numeric": {}, "categorical": {}},
    }

    # Column dtypes & null %
    for c in df.columns:
        profile["columns"].append({"name": c, "dtype": str(df[c].dtype)})
        null_rate = float(df[c].isna().mean() * 100) if len(df) else 0.0
        profile["null_pct"][c] = round(null_rate, 2)

    # Numeric stats
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    for c in num_cols:
        s = df[c].dropna()
        if s.empty:
            continue
        try:
            profile["stats"]["numeric"][c] = {
                "min": _safe_float(s.min()),
                "max": _safe_float(s.max()),
                "mean": _safe_float(s.mean()),
                "median": _safe_float(s.median()),
                "std": _safe_float(s.std(ddof=1)),
            }
        except Exception:
            # Be resilient; skip if any unexpected issue
            pass

    # Categorical stats
    cat_cols = [c for c in df.columns if pd.api.types.is_categorical_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])]
    for c in cat_cols:
        s = df[c].dropna().astype(str)
        if s.empty:
            continue
        try:
            vc = s.value_counts(dropna=True)
            top = list(vc.head(max_distinct_preview).items())
            profile["stats"]["categorical"][c] = {
                "distinct_count": int(vc.shape[0]),
                "top_values": [(str(k), int(v)) for k, v in top],
            }
        except Exception:
            pass

    # Optional correlations
    if compute_correlations and len(num_cols) >= 2:
        try:
            corr = df[num_cols].corr(numeric_only=True)
            profile["correlations"] = {"pearson": corr.round(4).to_dict()}
        except Exception:
            pass

    return profile


def _safe_float(x: Any) -> Optional[float]:
    try:
        f = float(x)
        if math.isfinite(f):
            return f
        return None
    except Exception:
        return None
