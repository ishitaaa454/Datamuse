from __future__ import annotations
from typing import Dict, Any, List, Optional, Tuple, Union
import math
import pandas as pd
import numpy as np


# Public API

def run_plan(
    plan: Dict[str, Any],
    df_map: Dict[str, pd.DataFrame],
    active_table: Optional[str] = None,
) -> Union[pd.DataFrame, int, float, str]:
    """
    Execute a structured plan over pandas.

    Args:
        plan: dict with keys like:
            - operation: "SELECT" | "AGGREGATE" | "EXTREME" | "TOPN" | "DESCRIBE"
            - table: optional (defaults to active_table)
            - columns: "*" or list[str]
            - filters: list[FilterSpec] (see _apply_filters)
            - group_by: list[str]
            - metrics: list[MetricSpec] like {"op":"sum","as":"total_revenue","col":"revenue"}
            - sort_by: list[{"by":"col","ascending":bool}] OR {"by":"col","ascending":bool}
            - limit: int
            - time_bucket: {"column":"date_col","freq":"M|W|D|Q|Y","label":"month"}
            - chart: {"type": "...", "encodings": {...}} (ignored by engine; UI uses it)
            - scalar: bool (hint to return a single value when possible)
        df_map: {table_name: DataFrame}
        active_table: default table name if plan["table"] is not set.

    Returns:
        pandas.DataFrame for tabular results, or scalar if plan resolves to a single value.
    """
    _validate_inputs(plan, df_map, active_table)

    table_name = plan.get("table") or active_table
    df = df_map[table_name].copy()

    # Normalize column index to plain strings
    df.columns = _stringify_cols(df.columns)

    # Optional time bucketing (before filters/aggregations usually makes sense)
    if plan.get("time_bucket"):
        df = _apply_time_bucket(df, plan["time_bucket"])

    # Filters
    if plan.get("filters"):
        df = _apply_filters(df, plan["filters"])

    op = (plan.get("operation") or "SELECT").upper().strip()

    # Short-circuit “DESCRIBE” (profile-like)
    if op == "DESCRIBE":
        return _describe_df(df)

    # Handle AGGREGATE / GROUP BY
    if op in ("AGGREGATE", "GROUPBY", "GROUP_BY"):
        result = _apply_groupby_aggregations(df, plan)
        result = _apply_sort(result, plan.get("sort_by"))
        result = _apply_limit(result, plan.get("limit"))
        return _maybe_scalar(result, plan)

    # Handle EXTREME (min/max by a column, with optional filters)
    if op == "EXTREME":
        result = _apply_extreme(df, plan)
        return _maybe_scalar(result, plan)

    # Handle TOPN
    if op == "TOPN":
        result = _apply_topn(df, plan)
        return _maybe_scalar(result, plan)

    # Default: SELECT-like
    result = _apply_select(df, plan)
    result = _apply_sort(result, plan.get("sort_by"))
    result = _apply_limit(result, plan.get("limit"))
    return _maybe_scalar(result, plan)


# Core helpers

def _apply_select(df: pd.DataFrame, plan: Dict[str, Any]) -> pd.DataFrame:
    cols = plan.get("columns", "*")
    if cols == "*" or cols is None:
        return df
    if isinstance(cols, str):
        cols = [cols]
    cols = [_ensure_col(df, c) for c in cols]
    return df[cols]


def _apply_groupby_aggregations(df: pd.DataFrame, plan: Dict[str, Any]) -> pd.DataFrame:
    group_cols: List[str] = [ _ensure_col(df, c) for c in (plan.get("group_by") or []) ]
    metrics: List[Dict[str, Any]] = plan.get("metrics") or []
    if not metrics:
        raise ValueError("AGGREGATE operation requires 'metrics'.")

    # Build agg dict: {alias: (col, func)}
    agg_instructions: Dict[str, Tuple[str, str]] = {}
    for m in metrics:
        op = (m.get("op") or "").lower()
        col = m.get("col")
        alias = m.get("as") or f"{op}_{col or 'rows'}"

        if op in ("count", "count_rows", "countrow", "rows"):
            agg_instructions[alias] = ("__ROWS__", "count")
            continue

        if col is None:
            raise ValueError("Metric missing 'col'.")
        col = _ensure_col(df, col)

        func = _agg_func_name(op)
        agg_instructions[alias] = (col, func)

    # Execute groupby agg
    if group_cols:
        g = df.groupby(group_cols, dropna=False)
        out = _execute_agg(g, agg_instructions)
        out = out.reset_index()
    else:
        out = _execute_agg_no_group(df, agg_instructions)

    # Optional additional “columns” selection post-agg
    cols = plan.get("columns")
    if cols and cols != "*":
        cols = [c for c in cols if c in out.columns]
        if cols:
            out = out[cols]
    return out


def _apply_extreme(df: pd.DataFrame, plan: Dict[str, Any]) -> pd.DataFrame:
    """
    EXTREME:
    {
      "operation": "EXTREME",
      "extreme": "max" | "min",
      "by": "column_to_rank",
      "columns": ["optional", "projection"],
      "limit": 1
    }
    """
    extreme = (plan.get("extreme") or "").lower()
    by = plan.get("by")
    if extreme not in ("max", "min") or not by:
        raise ValueError("EXTREME requires 'extreme' ('max'|'min') and 'by' column.")

    by_col = _ensure_col(df, by)
    asc = (extreme == "min")
    df2 = df.sort_values(by=by_col, ascending=asc, kind="stable")

    limit = plan.get("limit", 1)
    df2 = df2.head(int(limit) if limit else 1)

    cols = plan.get("columns")
    if cols and cols != "*":
        cols = [_ensure_col(df2, c) for c in cols]
        df2 = df2[cols]
    return df2


def _apply_topn(df: pd.DataFrame, plan: Dict[str, Any]) -> pd.DataFrame:
    """
    TOPN over (optional) group_by + metric sort:
    {
      "operation": "TOPN",
      "group_by": ["optional","keys"],
      "metric": {"op":"sum","col":"revenue","as":"total_revenue"},
      "n": 10,
      "ascending": false
    }
    """
    n = int(plan.get("n", plan.get("limit", 10)) or 10)
    metric = plan.get("metric")
    if not metric or "op" not in metric:
        raise ValueError("TOPN requires a 'metric' with 'op' and 'col' (except count).")

    group_cols = [ _ensure_col(df, c) for c in (plan.get("group_by") or []) ]

    # Build agg metric
    op = metric["op"].lower()
    if op in ("count", "count_rows", "rows"):
        agg_map = {"__metric__": ("__ROWS__", "count")}
    else:
        col = _ensure_col(df, metric.get("col"))
        agg_map = {"__metric__": (col, _agg_func_name(op))}

    if group_cols:
        g = df.groupby(group_cols, dropna=False)
        out = _execute_agg(g, agg_map).reset_index()
    else:
        out = _execute_agg_no_group(df, agg_map)

    asc = bool(plan.get("ascending", False))
    out = out.sort_values(by="__metric__", ascending=asc, kind="stable").head(n)

    alias = metric.get("as") or metric.get("col") or "metric"
    out = out.rename(columns={"__metric__": alias})

    cols = plan.get("columns")
    if cols and cols != "*":
        keep = [c for c in cols if c in out.columns]
        if keep:
            out = out[keep]
    return out


def _apply_filters(df: pd.DataFrame, filters: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    FilterSpec examples:
      {"col":"city","op":"eq","val":"Pune"}
      {"col":"price","op":"gt","val":500}
      {"col":"category","op":"in","val":["A","B"]}
      {"col":"date","op":"between","val":["2024-01-01","2024-12-31"]}
      {"col":"name","op":"contains","val":"toy"}
      {"col":"name","op":"regex","val":"^SKU-\\d+$"}
      {"col":"qty","op":"notnull"}  / {"col":"qty","op":"isnull"}
    """
    mask = pd.Series(True, index=df.index)
    for f in filters:
        col = _ensure_col(df, f.get("col"))
        op = (f.get("op") or "eq").lower()
        val = f.get("val", None)

        s = df[col]

        if op == "eq":
            mask &= s.eq(val)
        elif op == "ne":
            mask &= s.ne(val)
        elif op == "gt":
            mask &= _coerce_num(s) > _coerce_scalar(val)
        elif op == "ge":
            mask &= _coerce_num(s) >= _coerce_scalar(val)
        elif op == "lt":
            mask &= _coerce_num(s) < _coerce_scalar(val)
        elif op == "le":
            mask &= _coerce_num(s) <= _coerce_scalar(val)
        elif op == "in":
            if not isinstance(val, (list, tuple, set)):
                raise ValueError("Filter 'in' expects a list/tuple/set.")
            mask &= s.isin(list(val))
        elif op == "nin":
            if not isinstance(val, (list, tuple, set)):
                raise ValueError("Filter 'nin' expects a list/tuple/set.")
            mask &= ~s.isin(list(val))
        elif op == "contains":
            mask &= s.astype(str).str.contains(str(val), case=False, na=False)
        elif op == "startswith":
            mask &= s.astype(str).str.startswith(str(val), na=False)
        elif op == "endswith":
            mask &= s.astype(str).str.endswith(str(val), na=False)
        elif op == "regex":
            mask &= s.astype(str).str.contains(str(val), regex=True, na=False)
        elif op == "between":
            if not isinstance(val, (list, tuple)) or len(val) != 2:
                raise ValueError("Filter 'between' expects [lo, hi].")
            lo, hi = val
            sdt = _coerce_datetime(s)
            lo = pd.to_datetime(lo, errors="coerce")
            hi = pd.to_datetime(hi, errors="coerce")
            mask &= sdt.ge(lo) & sdt.le(hi)
        elif op == "isnull":
            mask &= s.isna()
        elif op == "notnull":
            mask &= s.notna()
        else:
            raise ValueError(f"Unsupported filter op: {op}")

    return df[mask]


def _apply_sort(df: pd.DataFrame, sort_by: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]]) -> pd.DataFrame:
    if not sort_by:
        return df
    if isinstance(sort_by, dict):
        sort_by = [sort_by]

    by_cols: List[str] = []
    ascending: List[bool] = []
    for s in sort_by:
        col = _ensure_col(df, s.get("by"))
        asc = bool(s.get("ascending", True))
        by_cols.append(col)
        ascending.append(asc)

    try:
        return df.sort_values(by=by_cols, ascending=ascending, kind="stable")
    except Exception as e:
        raise ValueError(f"Sort failed: {e}")


def _apply_limit(df: pd.DataFrame, limit: Optional[int]) -> pd.DataFrame:
    if not limit:
        return df
    try:
        n = int(limit)
        if n <= 0:
            return df.head(0)
        return df.head(n)
    except Exception:
        return df


def _apply_time_bucket(df: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
    """
    spec: {"column":"date_col","freq":"M|W|D|Q|Y","label":"month"}
    Adds a new column with bucketed period start (as Timestamp), then can be used in group_by.
    """
    col = spec.get("column")
    freq = (spec.get("freq") or "").upper()
    label = spec.get("label") or freq

    if not col or col not in df.columns:
        raise ValueError("time_bucket requires a valid 'column' in the DataFrame.")

    s = _coerce_datetime(df[col])

    # Map freq tokens to Pandas offset aliases
    freq_map = {
        "D": "D",
        "W": "W-MON",   # Week buckets start Monday (adjust as needed)
        "M": "MS",      # Month start
        "Q": "QS",      # Quarter start
        "Y": "YS",      # Year start
        "YEAR": "YS",
        "MONTH": "MS",
        "WEEK": "W-MON",
        "DAY": "D",
        "QUARTER": "QS",
    }
    pfreq = freq_map.get(freq, freq_map.get(freq.title(), "MS"))

    bucket_col = f"bucket_{label}"
    df = df.copy()
    df[bucket_col] = s.dt.to_period(pfreq).dt.start_time
    return df


# Aggregation helpers

def _execute_agg(grouped: pd.core.groupby.generic.DataFrameGroupBy, agg_map: Dict[str, Tuple[str, str]]) -> pd.DataFrame:
    """
    grouped: DataFrameGroupBy
    agg_map: {alias: (col_name | "__ROWS__", func_name)}
    """
    out = pd.DataFrame(index=grouped.size().index)
    for alias, (col, func) in agg_map.items():
        if col == "__ROWS__":
            series = grouped.size()
        else:
            series = _apply_series_agg(grouped[col], func)
        out[alias] = series
    return out


def _execute_agg_no_group(df: pd.DataFrame, agg_map: Dict[str, Tuple[str, str]]) -> pd.DataFrame:
    rows = {}
    for alias, (col, func) in agg_map.items():
        if col == "__ROWS__":
            val = len(df)
        else:
            val = _apply_series_agg(df[col], func)
            # If aggregation returns a Series (rare), reduce it
            if isinstance(val, pd.Series):
                val = val.iloc[0] if not val.empty else np.nan
        rows[alias] = val
    return pd.DataFrame([rows])


def _apply_series_agg(obj: Union[pd.core.groupby.SeriesGroupBy, pd.Series], func: str):
    func = func.lower()
    if func in ("sum", "avg", "mean", "min", "max", "median", "std", "var", "nunique"):
        if func == "avg":
            func = "mean"
        return getattr(obj, func)()
    if func in ("count",):
        return obj.count()
    raise ValueError(f"Unsupported aggregation: {func}")


def _agg_func_name(op: str) -> str:
    op = op.lower()
    if op in ("sum", "mean", "avg", "min", "max", "median", "std", "var", "count", "nunique"):
        return "mean" if op == "avg" else op
    raise ValueError(f"Unsupported metric op: {op}")


# Utilities & safety

def _ensure_col(df: pd.DataFrame, col: Optional[str]) -> str:
    if not col:
        raise ValueError("Column name missing in plan.")
    if col in df.columns:
        return col
    # Case-insensitive fallback
    matches = [c for c in df.columns if str(c).lower() == str(col).lower()]
    if matches:
        return matches[0]
    raise ValueError(f"Column '{col}' not found in DataFrame. Available: {list(df.columns)}")


def _stringify_cols(cols) -> List[str]:
    return [str(c) for c in list(cols)]


def _coerce_num(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s
    return pd.to_numeric(s, errors="coerce")


def _coerce_scalar(val: Any) -> Any:
    if isinstance(val, str) and val.strip():
        # try numeric
        try:
            if "." in val or "," in val:
                return float(val.replace(",", ""))
            return int(val)
        except Exception:
            return val
    return val


def _coerce_datetime(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    return pd.to_datetime(s, errors="coerce", dayfirst=_maybe_dayfirst(s))


def _maybe_dayfirst(s: pd.Series) -> bool:
    try:
        sample = s.dropna().astype(str).head(200)
        slashed = sample[sample.str.contains("/", regex=True)]
        hits = slashed.str.contains(r"\b([12][0-9]|3[01]|0?[1-9])/[01]?[0-9]/\d{2,4}\b", regex=True).mean()
        return bool(hits >= 0.5)
    except Exception:
        return False


def _describe_df(df: pd.DataFrame) -> pd.DataFrame:
    # Compact describe that works for both numeric and non-numeric columns
    num = df.describe(include=[np.number]).T
    obj = df.describe(include=[object, "category"]).T
    num["dtype"] = "numeric"
    obj["dtype"] = "object/category"
    out = pd.concat([num, obj], axis=0, sort=False).fillna("")
    out.index.name = "column"
    return out.reset_index()


def _maybe_scalar(result: pd.DataFrame, plan: Dict[str, Any]) -> Union[pd.DataFrame, int, float, str]:
    """
    If plan['scalar'] is True and result is a single value table, return the scalar.
    Also return scalar for obvious single-cell results.
    """
    want_scalar = bool(plan.get("scalar", False))
    if result.shape == (1, 1) or want_scalar:
        try:
            val = result.iat[0, 0]
            if hasattr(val, "item"):
                return val.item()
            return val
        except Exception:
            pass
    return result

# --- Validation helper for app integration ---

def _validate_inputs(plan: Dict[str, Any], df_map: Dict[str, pd.DataFrame], active_table: Optional[str]) -> None:
    """Ensure that the plan and dataframe mapping are valid."""
    if not isinstance(plan, dict):
        raise ValueError("Plan must be a dict.")
    if not isinstance(df_map, dict) or not df_map:
        raise ValueError("df_map must be a non-empty dict of DataFrames.")
    table = plan.get("table") or active_table
    if not table:
        raise ValueError("No table specified and no active table provided.")
    if table not in df_map:
        lower = {k.lower(): k for k in df_map.keys()}
        if table.lower() in lower:
            plan["table"] = lower[table.lower()]
        else:
            raise ValueError(f"Table '{table}' not found. Available: {list(df_map.keys())}")
