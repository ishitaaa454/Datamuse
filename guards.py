from __future__ import annotations

from typing import Dict, Any, List, Optional
import re


# ---------------------------
# Public API expected by app.py
# ---------------------------

def enforce_limits() -> Dict[str, int]:
    """
    Hard UI safety caps. You can tune these or make them dynamic per dataset size.
    """
    return {
        "max_rows": 50_000,   # cap result rows returned to UI
        "max_cols": 100,      # cap displayed columns
    }


def build_constraints(schema: Dict[str, Any]) -> Dict[str, Any]:
    """
    Constraints passed to the LLM planner. Keep it small & explicit.
    """
    columns = _schema_columns(schema)
    numeric_cols = [c["name"] for c in columns if _is_numeric_dtype(c.get("dtype", ""))]

    return {
        "default_table": "data",            # your app registers single-CSV as 'data'
        "row_cap": 50_000,                  # ask LLM to avoid huge outputs
        "max_top_n": 50,                    # cap for Top-N unless user asks otherwise
        "allowed_charts": ["table", "bar", "line", "area", "scatter", "hist", "box", "heatmap"],
        "no_select_star_without_limit": True,
        # Optional nudge for the planner to suggest a sane y-axis when user only says "plot"
        "preferred_metric_candidates": numeric_cols[:6],
    }


def needs_clarification(question: str, schema: Dict[str, Any]) -> Optional[str]:
    """
    Return a concise clarification question if the user's ask is ambiguous.
    Otherwise return None.
    """
    q = (question or "").strip()
    if not q:
        return "What would you like to see from the dataset?"

    ql = q.lower()
    cols = _schema_columns(schema)
    col_names = [c["name"] for c in cols]
    numeric_cols = [c["name"] for c in cols if _is_numeric_dtype(c.get("dtype", ""))]
    dt_cols = [c["name"] for c in cols if _is_datetime_dtype(c.get("dtype", ""))]
    cat_cols = [c["name"] for c in cols if not _is_numeric_dtype(c.get("dtype", "")) and not _is_datetime_dtype(c.get("dtype", ""))]

    # If user mentions a column that exists, it's probably specific enough.
    mentioned_cols = _columns_mentioned(ql, col_names)

    # 1) Aggregation/extreme without a metric column, with multiple numeric options.
    if _mentions_any(ql, {"sum", "avg", "average", "mean", "median", "max", "min", "highest", "lowest"}) \
       and not mentioned_cols and len(numeric_cols) >= 2:
        examples = ", ".join(numeric_cols[:4])
        return f"Which numeric column should I use for that calculation? (e.g., {examples})"

    # 2) "top/bottom N" with multiple numeric candidates and no metric specified.
    if _mentions_any(ql, {"top", "bottom", "largest", "smallest", "highest", "lowest"}) \
       and not mentioned_cols and len(numeric_cols) >= 2:
        examples = ", ".join(numeric_cols[:4])
        return f"What should I rank by? Pick a metric column. (e.g., {examples})"

    # 3) Grouping requested but no group key obvious.
    if _mentions_any(ql, {"group by", "groupby", "per ", "by ", "breakdown", "bucket"}) \
       and not mentioned_cols and (len(cat_cols) + len(dt_cols)) >= 2:
        # prioritize categorical then datetime
        candidates = (cat_cols[:3] or []) + ([dt_cols[0]] if dt_cols else [])
        examples = ", ".join(candidates[:4]) if candidates else "a categorical or date column"
        return f"Group by which column? (e.g., {examples})"

    # 4) Time words but no date column available.
    if _mentions_any(ql, {"today", "yesterday", "this month", "last month", "this year", "last year", "monthly", "weekly", "daily"}) \
       and not dt_cols:
        return "Your data has no detected date/time column. Which column should represent time for this analysis?"

    # 5) Chart request without any encodings implied and many columns present.
    if _mentions_any(ql, {"chart", "plot", "graph", "visualize", "visualisation", "visualization"}) \
       and not mentioned_cols and len(col_names) >= 4:
        # Propose a default x/y suggestion.
        x_hint = (dt_cols[0] if dt_cols else (cat_cols[0] if cat_cols else None))
        y_hint = (numeric_cols[0] if numeric_cols else None)
        if x_hint and y_hint:
            return f"Which columns should be on x and y? (e.g., x = {x_hint}, y = {y_hint})"
        if y_hint:
            return f"Which column should be on the x-axis for the chart? (y could be {y_hint})"
        return "Which columns should be on the x and y axes for the chart?"

    # 6) Percentage requested but denominator ambiguous.
    if _mentions_any(ql, {"percent", "percentage", "% of"}) and len(numeric_cols) >= 2 and not mentioned_cols:
        examples = ", ".join(numeric_cols[:4])
        return f"Percentage of which metric and relative to what total? Pick the metric column (e.g., {examples}) and the grouping or total."

    # If nothing seems ambiguous, proceed.
    return None


# ---------------------------
# Helpers
# ---------------------------

_NUMERIC_HINTS = {"int", "int64", "float", "float64", "double", "number", "Int64"}
_DATETIME_HINTS = {"datetime", "datetime64", "datetime64[ns]", "timestamp", "date", "time"}

def _schema_columns(schema: Dict[str, Any]) -> List[Dict[str, Any]]:
    cols = schema.get("columns") or []
    # Some profiles may encode columns as list[str]; normalize to dicts.
    out = []
    for c in cols:
        if isinstance(c, dict):
            name = str(c.get("name"))
            dtype = str(c.get("dtype", ""))
        else:
            name = str(c)
            dtype = ""
        if name:
            out.append({"name": name, "dtype": dtype})
    return out


def _is_numeric_dtype(dtype: str) -> bool:
    d = (dtype or "").lower()
    return any(h in d for h in _NUMERIC_HINTS)


def _is_datetime_dtype(dtype: str) -> bool:
    d = (dtype or "").lower()
    return any(h in d for h in _DATETIME_HINTS)


def _mentions_any(text: str, words: set) -> bool:
    for w in words:
        if w in text:
            return True
    return False


def _columns_mentioned(q_lower: str, col_names: List[str]) -> List[str]:
    """
    Detect explicit column mentions in the question (case-insensitive, token-boundary aware).
    """
    hits = []
    for c in col_names:
        c_norm = str(c).strip()
        if not c_norm:
            continue
        # Make a safe regex that matches the column as a word-ish token
        pat = r"(?:^|[^a-z0-9_])" + re.escape(c_norm.lower()) + r"(?:$|[^a-z0-9_])"
        if re.search(pat, q_lower):
            hits.append(c_norm)
    return hits
