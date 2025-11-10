from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

# Public API
def hash_file(data: bytes, algo: str = "blake2b") -> str:
    """
    Return a short, stable hex digest for uploaded bytes.
    Defaults to BLAKE2b for speed + collision resistance.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("hash_file expects bytes.")
    if algo.lower() == "sha256":
        h = hashlib.sha256()
    else:
        # 16-byte digest is compact but strong enough for cache keys
        h = hashlib.blake2b(digest_size=16)
    h.update(data)
    return h.hexdigest()


def explain_plan(plan: Dict[str, Any]) -> str:
    """
    Convert a Structured Plan dict into a concise, readable explanation.
    Safe against missing keys and unexpected shapes.
    """
    if not isinstance(plan, dict) or not plan:
        return "No plan available."

    op = _u(plan.get("operation", "SELECT")).upper()
    tbl = _u(plan.get("table", "data"))
    cols = plan.get("columns", "*")
    filters = plan.get("filters") or []
    group_by = _list(plan.get("group_by"))
    metrics = plan.get("metrics") or []
    sort_by = plan.get("sort_by")
    limit = plan.get("limit")
    time_bucket = plan.get("time_bucket") or {}
    chart = (plan.get("chart") or {}).get("type", "table")
    has_sql = bool((plan.get("sql") or "").strip())

    parts: List[str] = []

    # Operation headline
    if op in {"AGGREGATE", "GROUPBY", "GROUP_BY"}:
        parts.append(f"Aggregating on `{tbl}`")
    elif op == "EXTREME":
        parts.append(f"Selecting {plan.get('extreme', 'max/min')} rows from `{tbl}`")
    elif op == "TOPN":
        parts.append(f"Top-N selection from `{tbl}`")
    elif op == "DESCRIBE":
        parts.append(f"Describing dataset `{tbl}`")
    else:
        parts.append(f"Selecting from `{tbl}`")

    # Projection / columns
    if cols == "*" or cols is None:
        parts.append("columns: *")
    else:
        parts.append(f"columns: {', '.join(map(_code, _list(cols)))}")

    # Time bucket
    if time_bucket.get("column") and time_bucket.get("freq"):
        label = time_bucket.get("label") or time_bucket.get("freq")
        parts.append(f"time bucket: {_code(time_bucket['column'])} by `{time_bucket['freq']}` → `bucket_{label}`")

    # Filters
    if filters:
        parts.append(f"filters: {format_filters(filters)}")

    # Group by + metrics
    if group_by:
        parts.append(f"group by: {', '.join(map(_code, group_by))}")

    if metrics:
        mtxt = []
        for m in metrics:
            opm = _u(m.get("op"))
            col = m.get("col")
            alias = m.get("as")
            if opm in {"count", "rows", "count_rows"}:
                mtxt.append(f"{opm}() as {_code(alias or 'rows')}")
            else:
                mtxt.append(f"{opm}({_code(col)}) as {_code(alias or f'{opm}_{col}')}")
        parts.append("metrics: " + "; ".join(mtxt))

    # Sort
    if sort_by:
        if isinstance(sort_by, dict):
            sort_by = [sort_by]
        sbits = []
        for s in sort_by:
            by = _code(_u(s.get("by")))
            asc = s.get("ascending", True)
            sbits.append(f"{by} {'ASC' if asc else 'DESC'}")
        parts.append("order by: " + ", ".join(sbits))

    # Limit
    if limit:
        parts.append(f"limit: {limit}")

    # Chart
    if chart:
        parts.append(f"chart: `{chart}`")

    # SQL presence
    parts.append("execution: " + ("DuckDB SQL" if has_sql else "Pandas plan"))

    # Optional planner notes
    if plan.get("notes"):
        parts.append(f"notes: {plan['notes']}")

    return " · ".join(parts)


def format_filters(filters: List[Dict[str, Any]]) -> str:
    """
    Turn a list of filter specs into a readable expression.
    Example:
      [{"col":"city","op":"eq","val":"Pune"},{"col":"price","op":"between","val":[10,50]}]
      -> "`city` = 'Pune' AND `price` between '10' and '50'"
    """
    if not filters:
        return ""
    out = []
    for f in filters:
        col = _code(_u(f.get("col")))
        op = _u(f.get("op")).lower()
        val = f.get("val")

        if op in {"eq", "=", "=="}:
            out.append(f"{col} = {quote(val)}")
        elif op in {"ne", "<>", "!="}:
            out.append(f"{col} ≠ {quote(val)}")
        elif op in {"gt", ">"}:
            out.append(f"{col} > {quote(val)}")
        elif op in {"ge", ">="}:
            out.append(f"{col} ≥ {quote(val)}")
        elif op in {"lt", "<"}:
            out.append(f"{col} < {quote(val)}")
        elif op in {"le", "<="}:
            out.append(f"{col} ≤ {quote(val)}")
        elif op == "in":
            out.append(f"{col} ∈ ({', '.join(map(quote, _list(val)))})")
        elif op in {"nin", "not_in"}:
            out.append(f"{col} ∉ ({', '.join(map(quote, _list(val)))})")
        elif op == "contains":
            out.append(f"lower({col}) LIKE '%{_safe_str(val).lower()}%'")
        elif op == "startswith":
            out.append(f"lower({col}) LIKE '{_safe_str(val).lower()}%'")
        elif op == "endswith":
            out.append(f"lower({col}) LIKE '%{_safe_str(val).lower()}'")
        elif op == "between":
            lo, hi = _between_bounds(val)
            out.append(f"{col} between {quote(lo)} and {quote(hi)}")
        elif op == "isnull":
            out.append(f"{col} IS NULL")
        elif op == "notnull":
            out.append(f"{col} IS NOT NULL")
        else:
            out.append(f"{col} {op} {quote(val)}")
    return " AND ".join(out)



# Small helpers


def _list(x: Any) -> List[Any]:
    if x is None:
        return []
    if isinstance(x, list):
        return x
    if isinstance(x, tuple):
        return list(x)
    return [x]

def _u(x: Any) -> str:
    return "" if x is None else str(x)

def _code(s: Any) -> str:
    s = _u(s)
    return f"`{s}`" if s else ""

def quote(v: Any) -> str:
    """Pretty-quote values for explanations (not for SQL)."""
    if v is None:
        return "NULL"
    if isinstance(v, (int, float)) and v == v:  # not NaN
        return str(v)
    return f"'{_safe_str(v)}'"

def _safe_str(v: Any) -> str:
    try:
        s = str(v)
        return s.replace("\n", " ").strip()
    except Exception:
        return ""

def _between_bounds(val: Any) -> (Optional[Any], Optional[Any]):
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return val[0], val[1]
    return None, None
