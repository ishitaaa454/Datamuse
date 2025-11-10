from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

# Public API

def render_chart(df: pd.DataFrame, chart_spec: Optional[Dict[str, Any]]) -> None:
    """
    Render an interactive chart based on a chart_spec of the form:
      {
        "type": "bar|line|area|scatter|hist|box|heatmap|table",
        "encodings": {
          "x": "colname",
          "y": "colname_or_metric",
          "color": "colname",
          "size": "colname",
          "facet_row": "colname",
          "facet_col": "colname",
          "tooltip": ["list","of","cols"]
        },
        "top_n": 50   # optional cap for categorical bars
      }

    Notes:
      - If encodings are incomplete, reasonable defaults are attempted.
      - For huge cardinality, results are capped (default 1,000 points; bar categories default to 50).
      - On any failure, displays a table instead of breaking the app.
    """
    spec = _normalize_spec(chart_spec)
    ctype = spec["type"]
    enc = spec["encodings"]

    # Fast exits
    if ctype == "table":
        st.dataframe(df, use_container_width=True, hide_index=True)
        return

    try:
        # Pre-flight: cap size & coerce types
        df = _trim_for_chart(df, ctype, enc, cap_points=1000, cap_categories=spec["top_n"])
        df = _coerce_for_chart(df, enc)

        # Route by chart type
        fig = None
        if ctype == "bar":
            fig = _bar(df, enc)
        elif ctype == "line":
            fig = _line(df, enc)
        elif ctype == "area":
            fig = _area(df, enc)
        elif ctype == "scatter":
            fig = _scatter(df, enc)
        elif ctype == "hist":
            fig = _hist(df, enc)
        elif ctype == "box":
            fig = _box(df, enc)
        elif ctype == "heatmap":
            fig = _heatmap(df, enc)
        else:
            # Unknown type → fallback to table
            st.dataframe(df, use_container_width=True, hide_index=True)
            return

        # Display
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.dataframe(df, use_container_width=True, hide_index=True)

    except Exception:
        # Graceful fallback
        st.info("Could not render the requested chart with the given encodings; showing table instead.")
        st.dataframe(df, use_container_width=True, hide_index=True)



# Normalization & safety


def _normalize_spec(chart_spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(chart_spec, dict):
        return {"type": "table", "encodings": {}, "top_n": 50}

    ctype = str(chart_spec.get("type") or "table").lower().strip()
    enc = chart_spec.get("encodings") or {}
    if not isinstance(enc, dict):
        enc = {}

    # Standardize keys
    enc_std = {}
    for k in ("x", "y", "color", "size", "facet_row", "facet_col", "tooltip"):
        if k in enc:
            enc_std[k] = enc[k]

    top_n = chart_spec.get("top_n")
    try:
        top_n = int(top_n) if top_n is not None else 50
    except Exception:
        top_n = 50

    # Sensible default if nothing specified
    if ctype in ("bar", "line", "area", "scatter", "hist", "box", "heatmap"):
        # Ensure x/y where possible
        if "x" not in enc_std and "y" in enc_std:
            pass  # allow y-only (e.g., hist/box)
        elif "x" not in enc_std and "y" not in enc_std:
            # We'll try to infer later
            enc_std["x"] = None
            enc_std["y"] = None

    return {"type": ctype, "encodings": enc_std, "top_n": top_n}


def _trim_for_chart(
    df: pd.DataFrame,
    ctype: str,
    enc: Dict[str, Any],
    cap_points: int = 1000,
    cap_categories: int = 50,
) -> pd.DataFrame:
    """
    Avoid rendering extremely heavy visuals.
    """
    df2 = df.copy()

    # Cap rows for point-heavy charts
    if ctype in ("scatter", "line", "area"):
        if len(df2) > cap_points:
            df2 = df2.head(cap_points)

    # Cap categories for bars/heatmaps
    if ctype in ("bar", "heatmap"):
        x = enc.get("x")
        if x and x in df2.columns and df2[x].nunique(dropna=False) > cap_categories:
            # Keep top categories by count if y absent; else by y sum
            y = enc.get("y")
            if y and y in df2.columns and pd.api.types.is_numeric_dtype(df2[y]):
                keep = (
                    df2.groupby(x, dropna=False)[y]
                    .sum()
                    .sort_values(ascending=False)
                    .head(cap_categories)
                    .index
                )
            else:
                keep = (
                    df2[x]
                    .value_counts(dropna=False)
                    .head(cap_categories)
                    .index
                )
            df2 = df2[df2[x].isin(keep)]

    return df2


def _coerce_for_chart(df: pd.DataFrame, enc: Dict[str, Any]) -> pd.DataFrame:
    """
    Coerce likely date axes to datetime; convert categoricals to strings for clean legends.
    """
    df2 = df.copy()
    for key in ("x", "y", "color", "facet_row", "facet_col"):
        col = enc.get(key)
        if isinstance(col, str) and col in df2.columns:
            s = df2[col]
            # Datetime coercion for axes
            if key in ("x", "y") and not pd.api.types.is_datetime64_any_dtype(s):
                # Heuristic: if many datestrings, parse
                sample = s.dropna().astype(str).head(100)
                if not sample.empty:
                    dt_ratio = pd.to_datetime(sample, errors="coerce", dayfirst=_maybe_dayfirst(sample)).notna().mean()
                    if dt_ratio >= 0.6:
                        df2[col] = pd.to_datetime(s, errors="coerce", dayfirst=_maybe_dayfirst(sample))

            # Clean categories/objects for legends/facets
            if (pd.api.types.is_categorical_dtype(s) or s.dtype == object) and key in ("color", "facet_row", "facet_col"):
                df2[col] = s.astype("string")
    return df2


def _maybe_dayfirst(sample: pd.Series) -> bool:
    try:
        slashed = sample[sample.str.contains("/", regex=True)]
        hits = slashed.str.contains(r"\b([12][0-9]|3[01]|0?[1-9])/[01]?[0-9]/\d{2,4}\b", regex=True).mean()
        return bool(hits >= 0.5)
    except Exception:
        return False


def _resolve_xy(df: pd.DataFrame, enc: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """
    Try to infer x/y if not provided:
      - Prefer date on x and numeric on y.
      - Otherwise first categorical/text on x, first numeric on y.
    """
    x = enc.get("x")
    y = enc.get("y")
    if isinstance(x, str) and x in df.columns and isinstance(y, str) and y in df.columns:
        return x, y

    # Find numeric columns
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    # Find datetime columns
    dtime = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    # Find categorical/text
    cat = [c for c in df.columns if c not in numeric and c not in dtime]

    if x is None and dtime:
        x = dtime[0]
    if y is None and numeric:
        y = numeric[0]
    if x is None and cat:
        x = cat[0]
    if y is None and numeric:
        y = numeric[0]
    return x, y



# Chart builders (Plotly)


def _bar(df: pd.DataFrame, enc: Dict[str, Any]):
    x, y = _resolve_xy(df, enc)
    color = enc.get("color")
    facet_row = enc.get("facet_row")
    facet_col = enc.get("facet_col")
    tooltip = enc.get("tooltip")

    if x is None and y is None:
        return None

    # If only one of x/y is numeric, map numeric to y and categorical/date to x
    if x is not None and y is None:
        # Count by x
        data = df[x].value_counts(dropna=False).reset_index()
        data.columns = [x, "count"]
        return px.bar(data, x=x, y="count", color=color, facet_row=facet_row, facet_col=facet_col, hover_data=tooltip)
    if y is not None and x is None:
        # Count by y label fallback
        data = df[y].value_counts(dropna=False).reset_index()
        data.columns = [y, "count"]
        return px.bar(data, x=y, y="count", color=color, facet_row=facet_row, facet_col=facet_col, hover_data=tooltip)

    return px.bar(
        df, x=x, y=y, color=color, facet_row=facet_row, facet_col=facet_col, hover_data=tooltip
    )


def _line(df: pd.DataFrame, enc: Dict[str, Any]):
    x, y = _resolve_xy(df, enc)
    color = enc.get("color")
    facet_row = enc.get("facet_row")
    facet_col = enc.get("facet_col")
    tooltip = enc.get("tooltip")

    if x is None or y is None:
        return None
    return px.line(df, x=x, y=y, color=color, facet_row=facet_row, facet_col=facet_col, hover_data=tooltip)


def _area(df: pd.DataFrame, enc: Dict[str, Any]):
    x, y = _resolve_xy(df, enc)
    color = enc.get("color")
    facet_row = enc.get("facet_row")
    facet_col = enc.get("facet_col")
    tooltip = enc.get("tooltip")

    if x is None or y is None:
        return None
    return px.area(df, x=x, y=y, color=color, facet_row=facet_row, facet_col=facet_col, hover_data=tooltip)


def _scatter(df: pd.DataFrame, enc: Dict[str, Any]):
    x, y = _resolve_xy(df, enc)
    color = enc.get("color")
    size = enc.get("size")
    facet_row = enc.get("facet_row")
    facet_col = enc.get("facet_col")
    tooltip = enc.get("tooltip")

    if x is None or y is None:
        return None
    return px.scatter(df, x=x, y=y, color=color, size=size, facet_row=facet_row, facet_col=facet_col, hover_data=tooltip)


def _hist(df: pd.DataFrame, enc: Dict[str, Any]):
    x = enc.get("x")
    color = enc.get("color")
    facet_row = enc.get("facet_row")
    facet_col = enc.get("facet_col")
    tooltip = enc.get("tooltip")

    # If no x provided, pick first numeric column
    if not x or x not in df.columns:
        nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if nums:
            x = nums[0]
        else:
            # fall back to bar on value_counts of first column
            first = df.columns[0]
            data = df[first].value_counts(dropna=False).reset_index()
            data.columns = [first, "count"]
            return px.bar(data, x=first, y="count")

    return px.histogram(df, x=x, color=color, facet_row=facet_row, facet_col=facet_col, hover_data=tooltip)


def _box(df: pd.DataFrame, enc: Dict[str, Any]):
    x = enc.get("x")
    y = enc.get("y")
    color = enc.get("color")
    facet_row = enc.get("facet_row")
    facet_col = enc.get("facet_col")
    tooltip = enc.get("tooltip")

    # If user gave only one numeric column, treat it as y
    if (not y or y not in df.columns) and x and x in df.columns and pd.api.types.is_numeric_dtype(df[x]):
        y, x = x, None

    if y and y in df.columns and (x is None or x in df.columns):
        return px.box(df, x=x, y=y, color=color, facet_row=facet_row, facet_col=facet_col, hover_data=tooltip)
    return None


def _heatmap(df: pd.DataFrame, enc: Dict[str, Any]):
    """
    Requires x, y (categorical/small-cardinality) and color as a numeric metric.
    If enc.color is missing but a numeric column exists, we use the first numeric.
    """
    x = enc.get("x")
    y = enc.get("y")
    z = enc.get("color")  # use 'color' channel for intensity
    tooltip = enc.get("tooltip")

    if not x or not y:
        return None

    if not z or z not in df.columns or not pd.api.types.is_numeric_dtype(df[z]):
        numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if numeric:
            z = numeric[0]
        else:
            return None

    # For large tables, sample to keep it readable
    dsmall = df[[x, y, z]].copy()
    # Aggregate duplicates (mean)
    dsmall = dsmall.groupby([x, y], dropna=False, as_index=False)[z].mean()

    return px.density_heatmap(dsmall, x=x, y=y, z=z, hover_data=tooltip, nbinsx=0, nbinsy=0)