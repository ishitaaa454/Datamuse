# llm_planner.py
# Gemini-powered planner with deterministic fast-paths for common intents
# (e.g., "highest/lowest/average <metric>") so we don't return SELECT * LIMIT 10.

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

# Optional Streamlit secrets (used if available)
try:
    import streamlit as st  # type: ignore
except Exception:  # pragma: no cover
    st = None  # type: ignore

# Gemini SDK
try:
    import google.generativeai as genai  # type: ignore
except Exception as _e:  # pragma: no cover
    genai = None  # type: ignore


DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-1.5-pro")
GEN_CONFIG = {
    "temperature": 0.1,
    "top_p": 0.9,
    "top_k": 32,
    "max_output_tokens": 2048,
    "response_mime_type": "application/json",
}

PLAN_JSON_SCHEMA = {
    "type": "object",
    "required": ["operation"],
    "properties": {
        "operation": {"type": "string"},
        "table": {"type": ["string", "null"]},
        "columns": {"anyOf": [{"type": "string", "enum": ["*"]},
                              {"type": "array", "items": {"type": "string"}},
                              {"type": "null"}]},
        "filters": {"type": ["array", "null"],
                    "items": {"type": "object",
                              "properties": {"col": {"type": "string"},
                                             "op": {"type": "string"},
                                             "val": {}},
                              "required": ["col", "op"]}},
        "group_by": {"type": ["array", "null"], "items": {"type": "string"}},
        "metrics": {"type": ["array", "null"],
                    "items": {"type": "object",
                              "properties": {"op": {"type": "string"},
                                             "col": {"type": ["string", "null"]},
                                             "as": {"type": ["string", "null"]}},
                              "required": ["op"]}},
        "sort_by": {"anyOf": [
            {"type": "object",
             "properties": {"by": {"type": "string"}, "ascending": {"type": "boolean"}},
             "required": ["by"]},
            {"type": "array",
             "items": {"type": "object",
                       "properties": {"by": {"type": "string"}, "ascending": {"type": "boolean"}},
                       "required": ["by"]}},
            {"type": "null"}
        ]},
        "limit": {"type": ["integer", "null"]},
        "time_bucket": {"type": ["object", "null"],
                        "properties": {"column": {"type": "string"},
                                       "freq": {"type": "string"},
                                       "label": {"type": ["string", "null"]}},
                        "required": ["column", "freq"]},
        "chart": {"type": ["object", "null"],
                  "properties": {"type": {"type": "string"},
                                 "encodings": {"type": "object"}}},
        "scalar": {"type": ["boolean", "null"]},
        "sql": {"type": ["string", "null"]},
        "notes": {"type": ["string", "null"]},
    },
}

# -------------------------
# Public API
# -------------------------

def make_plan(
    question: str,
    schema: Dict[str, Any],
    samples: Optional[List[Dict[str, Any]]] = None,
    constraints: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Convert NL question → Structured Plan (+ SQL).
    First, try deterministic fast-paths (EXTREME/AVERAGE) using column-name matching.
    If no fast-path applies, fall back to Gemini.
    """
    default_table = (constraints or {}).get("default_table") or "data"
    compact = _compact_schema(schema)

    # ---- FAST-PATH: handle “highest/lowest/average …” reliably without LLM ----
    fp = _fastpath(question, compact, default_table=default_table)
    if fp:
        # Also synthesize a tiny SQL so DuckDB mode works instantly
        if not fp.get("sql"):
            fp["sql"] = _synthesize_sql(fp, default_table, compact)
        return _normalize_plan(fp, default_table)

    # ---- LLM path ----
    _ensure_gemini_configured()
    sys = _SYSTEM_PROMPT
    user = {
        "question": question,
        "default_table": default_table,
        "schema": compact,
        "samples": (samples or [])[:5],
        "constraints": _compact_constraints(constraints or {}),
        "contract_schema": PLAN_JSON_SCHEMA,
        "examples": _EXAMPLES,
    }
    model = _get_model()
    rsp = model.generate_content(
        [
            {"role": "system", "parts": [{"text": sys}]},
            {"role": "user", "parts": [{"text": json.dumps(user, ensure_ascii=False)}]},
        ],
        generation_config=GEN_CONFIG,
    )
    text = _first_text(rsp)
    plan = _parse_json(text)
    plan = _normalize_plan(plan, default_table)
    if not plan.get("sql"):
        plan["sql"] = _synthesize_sql(plan, default_table, compact)
    return plan


def repair_plan(
    question: str,
    bad_sql: str,
    error: str,
    schema: Dict[str, Any],
    constraints: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    _ensure_gemini_configured()
    compact = _compact_schema(schema)
    default_table = (constraints or {}).get("default_table") or "data"

    sys = _SYSTEM_REPAIR_PROMPT
    user = {
        "question": question,
        "bad_sql": bad_sql,
        "error": error,
        "default_table": default_table,
        "schema": compact,
        "constraints": _compact_constraints(constraints or {}),
        "contract_schema": PLAN_JSON_SCHEMA,
    }
    model = _get_model()
    rsp = model.generate_content(
        [
            {"role": "system", "parts": [{"text": sys}]},
            {"role": "user", "parts": [{"text": json.dumps(user, ensure_ascii=False)}]},
        ],
        generation_config=GEN_CONFIG,
    )
    text = _first_text(rsp)
    plan = _parse_json(text)
    plan = _normalize_plan(plan, default_table)
    if not plan.get("sql"):
        plan["sql"] = _synthesize_sql(plan, default_table, compact)
    return plan

# -------------------------
# FAST-PATHS (deterministic)
# -------------------------

_EXTREME_WORDS_MAX = {"max", "maximum", "highest", "largest", "peak", "best", "greatest"}
_EXTREME_WORDS_MIN = {"min", "minimum", "lowest", "smallest", "worst", "least"}
_AVG_WORDS = {"avg", "average", "mean", "typical"}
_TOPN_WORDS = {"top", "bottom", "first", "last", "leading", "trailing"}

_METRIC_HINTS = {
    # question substring → column-name substring priorities (lower = better)
    "unemployment": ["unemployment_rate", "unemployment", "jobless", "unemp", "unemployed"],
    "inflation": ["inflation_rate", "inflation", "cpi", "price_index"],
    "gdp": ["gdp", "gross_domestic", "economic_output"],
    "population": ["population", "pop", "people", "residents"],
    "sales": ["sales", "revenue", "amount", "turnover"],
    "price": ["price", "unit_price", "cost", "value"],
    "quantity": ["quantity", "qty", "units", "count", "volume"],
    "speed": ["speed", "vehicle_speed", "engine_speed", "velocity"],
    "rate": ["rate", "ratio", "percent", "pct", "percentage"],
    "income": ["income", "salary", "wage", "earnings", "pay"],
    "expense": ["expense", "cost", "spending", "expenditure"],
    "profit": ["profit", "margin", "earnings", "gain"],
    "loss": ["loss", "deficit", "shortfall"],
    "growth": ["growth", "increase", "rise", "expansion"],
    "decline": ["decline", "decrease", "drop", "reduction"],
}

def _fastpath(question: str, compact_schema: Dict[str, Any], default_table: str) -> Optional[Dict[str, Any]]:
    """Return a plan if we can confidently detect EXTREME/AVERAGE/TOPN intent."""
    q = (question or "").strip().lower()
    if not q:
        return None

    cols = compact_schema.get("columns", [])
    num_cols = [c["name"] for c in cols if _is_numeric_dtype(c.get("dtype", ""))]
    if not num_cols:
        return None

    # pick best matching numeric column for the asked metric
    metric_col = _pick_metric_column(q, num_cols)

    # TOP N detection FIRST (before EXTREME to catch "top 5", "bottom 10", etc.)
    topn_match = _detect_topn(q)
    if topn_match:
        n, is_ascending = topn_match
        if not metric_col:
            if len(num_cols) == 1:
                metric_col = num_cols[0]
            else:
                return None
        
        # Determine if we need grouping (look for "by", "per", "each")
        group_col = _detect_grouping_column(q, cols)
        
        if group_col:
            return {
                "operation": "TOPN",
                "table": default_table,
                "n": n,
                "metric": {"op": "sum", "col": metric_col, "ascending": is_ascending},
                "group_by": [group_col],
                "limit": n,
                "chart": {"type": "bar", "encodings": {"x": group_col, "y": metric_col}},
                "notes": f"Fast-path TOP-N on `{metric_col}` grouped by `{group_col}` inferred from question.",
            }
        else:
            # Simple top N without grouping
            return {
                "operation": "EXTREME",
                "table": default_table,
                "extreme": "min" if is_ascending else "max",
                "by": metric_col,
                "columns": ["*"],
                "limit": n,
                "scalar": False,
                "chart": {"type": "table", "encodings": {}},
                "notes": f"Fast-path TOP-{n} on `{metric_col}` inferred from question.",
            }

    # EXTREME: highest/lowest (single result) - but exclude if already handled by TOP N
    extreme_words_check = any(w in q for w in _EXTREME_WORDS_MAX | _EXTREME_WORDS_MIN)
    if extreme_words_check and not _has_number_before_extreme_word(q):
        if not metric_col:
            # fall back: if only one numeric, use it
            if len(num_cols) == 1:
                metric_col = num_cols[0]
            else:
                return None  # ambiguous; let LLM handle/ask follow-up
        extreme = "max" if any(w in q for w in _EXTREME_WORDS_MAX) else "min"
        return {
            "operation": "EXTREME",
            "table": default_table,
            "extreme": extreme,
            "by": metric_col,
            "columns": ["*"],
            "limit": 1,
            "scalar": False,
            "chart": {"type": "table", "encodings": {}},
            "notes": f"Fast-path EXTREME on `{metric_col}` inferred from question.",
        }

    # AVERAGE (single scalar)
    if any(w in q for w in _AVG_WORDS):
        if not metric_col:
            if len(num_cols) == 1:
                metric_col = num_cols[0]
            else:
                return None
        alias = f"avg_{metric_col}"
        return {
            "operation": "AGGREGATE",
            "table": default_table,
            "metrics": [{"op": "mean", "col": metric_col, "as": alias}],
            "columns": [alias],
            "scalar": True,
            "chart": {"type": "table", "encodings": {}},
            "notes": f"Fast-path AVERAGE for `{metric_col}` inferred from question.",
        }

    # TIME-BASED AGGREGATION detection (e.g., "monthly sales", "yearly growth")
    time_pattern = _detect_time_aggregation(q, cols)
    if time_pattern:
        time_col, freq = time_pattern
        if not metric_col:
            if len(num_cols) == 1:
                metric_col = num_cols[0]
            else:
                return None
                
        return {
            "operation": "AGGREGATE",
            "table": default_table,
            "time_bucket": {"column": time_col, "freq": freq},
            "metrics": [{"op": "sum", "col": metric_col, "as": f"{freq}_{metric_col}"}],
            "group_by": [f"{freq}_{time_col}"],
            "chart": {"type": "line", "encodings": {"x": f"{freq}_{time_col}", "y": f"{freq}_{metric_col}"}},
            "notes": f"Fast-path time-based aggregation on `{metric_col}` by `{freq}` inferred from question.",
        }

    return None


def _pick_metric_column(q: str, numeric_cols: List[str]) -> Optional[str]:
    """Choose a numeric column by fuzzy name match to the question text."""
    qn = re.sub(r"[^a-z0-9_]+", " ", q)
    candidates = []

    # Priority 1: exact column name appears in question
    for c in numeric_cols:
        cn = c.lower()
        if cn in qn:
            candidates.append((0, c))

    # Priority 2: hint dictionary (domain-specific matching)
    for key, hints in _METRIC_HINTS.items():
        if key in qn:
            for rank, hint in enumerate(hints, start=1):
                for c in numeric_cols:
                    if hint in c.lower():
                        candidates.append((rank, c))
    
    # Priority 3: partial word matches (e.g., "employ" matches "unemployment") 
    qwords = [w for w in qn.split() if len(w) >= 3]
    for c in numeric_cols:
        cn = c.lower()
        for qword in qwords:
            if qword in cn or cn in qword:
                # Score by match quality
                if qword == cn:
                    candidates.append((5, c))  # exact word match
                elif qword in cn:
                    candidates.append((6, c))  # question word is substring of column
                elif cn in qword:
                    candidates.append((7, c))  # column is substring of question word

    # Priority 4: token overlap between question and column name
    qtokens = [t for t in qn.split() if len(t) >= 3]
    for c in numeric_cols:
        cn_tokens = re.split(r"[_\s]+", c.lower())
        overlap = len(set(qtokens) & set(cn_tokens))
        if overlap:
            candidates.append((10 - overlap, c))  # more overlap → higher priority
    
    # Priority 5: if question contains numeric keywords but no specific column match,
    # prefer columns with common numeric indicators
    if not candidates and any(indicator in qn for indicator in ["rate", "percent", "number", "count", "total", "sum", "average"]):
        for c in numeric_cols:
            cn = c.lower()
            if any(indicator in cn for indicator in ["rate", "percent", "pct", "count", "total", "sum", "avg"]):
                candidates.append((15, c))

    if not candidates:
        return None

    # Remove duplicates, keeping best score
    seen = {}
    for score, col in candidates:
        if col not in seen or score < seen[col]:
            seen[col] = score
    
    # Sort by score, then by shorter name (less specific usually better)
    final_candidates = [(score, col) for col, score in seen.items()]
    final_candidates.sort(key=lambda x: (x[0], len(x[1])))
    
    return final_candidates[0][1]

# -------------------------
# Gemini helpers + parsing
# -------------------------

def _ensure_gemini_configured() -> None:
    if genai is None:
        raise RuntimeError("google-generativeai is not installed. pip install google-generativeai")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key and st is not None:
        try:
            api_key = st.secrets.get("GEMINI_API_KEY")  # type: ignore
        except Exception:
            api_key = None
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found. Set env var or Streamlit secret.")
    genai.configure(api_key=api_key)

def _get_model():
    return genai.GenerativeModel(DEFAULT_MODEL)

def _first_text(rsp: Any) -> str:
    try:
        if hasattr(rsp, "text") and rsp.text:
            return rsp.text
    except Exception:
        pass
    try:
        cand = rsp.candidates[0]
        parts = cand.content.parts
        return "".join(getattr(p, "text", "") for p in parts)
    except Exception:
        return ""

def _parse_json(text: str) -> Dict[str, Any]:
    if not text:
        return {}
    fence = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)
    cleaned = fence.sub("", text).strip()
    try:
        if cleaned.startswith("{"):
            return json.loads(cleaned)
    except Exception:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = cleaned[start:end+1]
        try:
            return json.loads(snippet)
        except Exception:
            pass
    try:
        return json.loads(text)
    except Exception:
        return {}

def _normalize_plan(plan: Dict[str, Any], default_table: str) -> Dict[str, Any]:
    plan = dict(plan or {})
    op = (plan.get("operation") or "SELECT").upper()
    plan["operation"] = op
    if not plan.get("table"):
        plan["table"] = default_table
    if "columns" not in plan:
        plan["columns"] = "*"
    if not plan.get("chart"):
        plan["chart"] = {"type": "table", "encodings": {}}
    if plan.get("limit") is None and op in ("SELECT", "TOPN", "EXTREME"):
        plan["limit"] = 50
    return plan

# -------------------------
# SQL synthesis (fallback)
# -------------------------

def _synthesize_sql(plan: Dict[str, Any], table: str, compact_schema: Dict[str, Any]) -> str:
    t = _sanitize_ident(table)
    op = plan.get("operation", "SELECT").upper()
    cols = plan.get("columns", "*")
    filters = plan.get("filters") or []
    where = _filters_to_sql(filters)

    if op == "SELECT":
        proj = "*" if cols == "*" else ", ".join(_col_list(cols))
        lim = f" LIMIT {int(plan.get('limit', 50))}" if plan.get("limit") else ""
        return f"SELECT {proj} FROM {t}{where}{lim}"

    if op in ("AGGREGATE", "GROUPBY", "GROUP_BY"):
        group = plan.get("group_by") or []
        metrics = plan.get("metrics") or []
        select_bits: List[str] = []
        group_bits: List[str] = []
        for g in group:
            select_bits.append(_col(g))
            group_bits.append(_col(g))
        for m in metrics:
            agg = (m.get("op") or "").lower()
            alias = m.get("as") or f"{agg}_{m.get('col') or 'rows'}"
            if agg in ("count", "count_rows", "rows"):
                select_bits.append(f"COUNT(*) AS {_ident(alias)}")
            else:
                c = _col(m.get("col"))
                fn = _agg_sql_func(agg)
                select_bits.append(f"{fn}({c}) AS {_ident(alias)}")
        select_sql = ", ".join(select_bits) if select_bits else "*"
        group_sql = f" GROUP BY {', '.join(group_bits)}" if group_bits else ""
        order_sql = ""
        sort_by = plan.get("sort_by")
        if sort_by:
            if isinstance(sort_by, dict):
                sort_by = [sort_by]
            order_cols = []
            for s in sort_by:
                by = _col(s.get("by"))
                asc = "ASC" if s.get("ascending", True) else "DESC"
                order_cols.append(f"{by} {asc}")
            if order_cols:
                order_sql = f" ORDER BY {', '.join(order_cols)}"
        lim = f" LIMIT {int(plan.get('limit', 50))}" if plan.get("limit") else ""
        return f"SELECT {select_sql} FROM {t}{where}{group_sql}{order_sql}{lim}"

    if op == "EXTREME":
        extreme = (plan.get("extreme") or "max").lower()
        by = plan.get("by") or (compact_schema["columns"][0]["name"] if compact_schema.get("columns") else "*")
        order = "DESC" if extreme == "max" else "ASC"
        proj = "*" if cols == "*" else ", ".join(_col_list(cols))
        lim = int(plan.get("limit", 1) or 1)
        return f"SELECT {proj} FROM {t}{where} ORDER BY {_col(by)} {order} LIMIT {lim}"

    if op == "TOPN":
        n = int(plan.get("n", plan.get("limit", 10)) or 10)
        metric = plan.get("metric") or {}
        group = plan.get("group_by") or []
        asc = "ASC" if metric.get("ascending", False) else "DESC"
        alias = metric.get("as") or metric.get("col") or "metric"
        if (metric.get("op") or "").lower() in ("count", "count_rows", "rows"):
            metric_expr = "COUNT(*)"
        else:
            fn = _agg_sql_func((metric.get("op") or "sum").lower())
            metric_expr = f"{fn}({_col(metric.get('col'))})"
        if group:
            group_cols_sql = ", ".join(_col_list(group))
            sub = f"SELECT {group_cols_sql}, {metric_expr} AS {_ident(alias)} FROM {t}{where} GROUP BY {group_cols_sql}"
            order = f" ORDER BY {_ident(alias)} {asc}"
            return f"SELECT * FROM ({sub}) AS sub{order} LIMIT {n}"
        else:
            sub = f"SELECT {metric_expr} AS {_ident(alias)} FROM {t}{where}"
            order = f" ORDER BY {_ident(alias)} {asc}"
            return f"SELECT * FROM ({sub}) AS sub{order} LIMIT {n}"

    return f"SELECT * FROM {t}{where} LIMIT {int(plan.get('limit', 50))}"

def _filters_to_sql(filters: List[Dict[str, Any]]) -> str:
    if not filters:
        return ""
    clauses = []
    for f in filters:
        col = _col(f.get("col"))
        op = (f.get("op") or "eq").lower()
        val = f.get("val", None)
        if op == "eq": clauses.append(f"{col} = { _sql_val(val) }")
        elif op == "ne": clauses.append(f"{col} <> { _sql_val(val) }")
        elif op == "gt": clauses.append(f"{col} > { _sql_val(val) }")
        elif op == "ge": clauses.append(f"{col} >= { _sql_val(val) }")
        elif op == "lt": clauses.append(f"{col} < { _sql_val(val) }")
        elif op == "le": clauses.append(f"{col} <= { _sql_val(val) }")
        elif op == "in" and isinstance(val, (list, tuple, set)):
            items = ", ".join(_sql_val(v) for v in val)
            clauses.append(f"{col} IN ({items})")
        elif op == "nin" and isinstance(val, (list, tuple, set)):
            items = ", ".join(_sql_val(v) for v in val)
            clauses.append(f"{col} NOT IN ({items})")
        elif op == "contains":
            clauses.append(f"LOWER(CAST({col} AS TEXT)) LIKE '%' || LOWER({_sql_val(val)}) || '%'")
        elif op == "startswith":
            clauses.append(f"LOWER(CAST({col} AS TEXT)) LIKE LOWER({_sql_val(val)}) || '%'")
        elif op == "endswith":
            clauses.append(f"LOWER(CAST({col} AS TEXT)) LIKE '%' || LOWER({_sql_val(val)})")
        elif op == "between" and isinstance(val, (list, tuple)) and len(val) == 2:
            lo, hi = val
            clauses.append(f"{col} BETWEEN {_sql_val(lo)} AND {_sql_val(hi)}")
        elif op == "isnull": clauses.append(f"{col} IS NULL")
        elif op == "notnull": clauses.append(f"{col} IS NOT NULL")
    return (" WHERE " + " AND ".join(clauses)) if clauses else ""

def _ident(x: str) -> str:
    x = str(x or "").strip()
    x = re.sub(r"[^0-9a-zA-Z_]+", "_", x)
    if not x or not re.match(r"[a-zA-Z_]", x[0]):
        x = f"c_{x or 'col'}"
    return x

def _sanitize_ident(x: str) -> str:
    x = str(x or "").strip()
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", x):
        return x
    escaped = x.replace('"', '""')
    return f'"{escaped}"'

def _col_list(cols: Any) -> List[str]:
    if cols == "*" or cols is None:
        return ["*"]
    if isinstance(cols, str):
        cols = [cols]
    return [_col(c) for c in cols]

def _col(c: Any) -> str:
    if str(c) == "*":
        return "*"
    return _sanitize_ident(str(c))

def _agg_sql_func(op: str) -> str:
    op = (op or "").lower()
    if op in ("sum", "avg", "mean", "min", "max", "median", "std", "var", "count", "nunique"):
        return "AVG" if op in ("avg", "mean") else ("COUNT" if op == "count" else op.upper())
    return "SUM"

def _sql_val(v: Any) -> str:
    try:
        if isinstance(v, bool):
            return "TRUE" if v else "FALSE"
        if isinstance(v, (int, float)) and v == v:
            return str(v)
        if isinstance(v, str) and re.fullmatch(r"[-+]?\d+(\.\d+)?", v.strip()):
            return v.strip()
    except Exception:
        pass
    s = str(v).replace("'", "''")
    return f"'{s}'"

# -------------------------
# Schema/constraints compaction
# -------------------------

_NUMERIC_HINTS = {"int", "int64", "float", "float64", "double", "number", "Int64"}

def _is_numeric_dtype(dtype: str) -> bool:
    d = (dtype or "").lower()
    return any(h in d for h in _NUMERIC_HINTS)

def _compact_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    out = {"rows": int(schema.get("rows", 0)),
           "cols": int(schema.get("cols", 0)),
           "columns": []}
    for c in schema.get("columns", []):
        out["columns"].append({"name": c.get("name") if isinstance(c, dict) else str(c),
                               "dtype": str(c.get("dtype", "")) if isinstance(c, dict) else ""})
    return out

def _compact_constraints(constraints: Dict[str, Any]) -> Dict[str, Any]:
    keep = {"row_cap", "max_top_n", "allowed_charts", "no_select_star_without_limit", "default_table"}
    return {k: v for k, v in (constraints or {}).items() if k in keep}

# -------------------------
# Prompts & examples
# -------------------------

_SYSTEM_PROMPT = """You are a senior data analyst that converts natural-language questions about a single tabular dataset into a STRICT JSON "Structured Plan" plus DuckDB-compatible SQL when possible.

RULES:
- Your entire response MUST be valid JSON only. No prose, no explanations.
- Adhere exactly to the provided JSON schema (contract_schema).
- Prefer generating a single SELECT/WITH query that DuckDB can run.
- Use ONLY columns present in the schema. Do not invent columns.
- Respect constraints: row caps, allowed chart types, avoid SELECT * without LIMIT, etc.
- If the question is ambiguous, choose a reasonable default and include a short note in `notes`.
- Choose an appropriate chart suggestion in `chart` (type and encodings).
- Always set the `table` key. If not specified in input, use `default_table`.
- Prefer standard SQL compatible with DuckDB (date_trunc, casts, etc.).
"""

_SYSTEM_REPAIR_PROMPT = """You fix broken DuckDB SQL/plans. Given the original question, the failing SQL, the exact error message, and the dataset schema, produce a corrected plan.

RULES:
- Output MUST be valid JSON only, following the same contract_schema.
- Include a corrected `sql` if possible; otherwise provide a plan engine_pandas can run.
- Use only columns present in the schema; never invent columns.
- Set `table` (use `default_table` if none is given).
- Keep changes minimal: fix the specific cause of failure.
"""

_EXAMPLES: List[Dict[str, Any]] = [
    {
        "question": "Top 10 products by total revenue in 2025; show a bar chart.",
        "default_table": "data",
        "schema": {
            "rows": 100000,
            "cols": 6,
            "columns": [
                {"name": "order_date", "dtype": "datetime64[ns]"},
                {"name": "product", "dtype": "string"},
                {"name": "revenue", "dtype": "float64"},
                {"name": "city", "dtype": "string"},
                {"name": "qty", "dtype": "Int64"},
                {"name": "category", "dtype": "category"}
            ]
        },
        "plan": {
            "operation": "AGGREGATE",
            "table": "data",
            "filters": [
                {"col": "order_date", "op": "between", "val": ["2025-01-01", "2025-12-31"]}
            ],
            "group_by": ["product"],
            "metrics": [{"op": "sum", "col": "revenue", "as": "total_revenue"}],
            "sort_by": {"by": "total_revenue", "ascending": False},
            "limit": 10,
            "chart": {"type": "bar", "encodings": {"x": "product", "y": "total_revenue"}},
            "sql": "SELECT product, SUM(revenue) AS total_revenue FROM data WHERE order_date BETWEEN '2025-01-01' AND '2025-12-31' GROUP BY product ORDER BY total_revenue DESC LIMIT 10"
        }
    },
    {
        "question": "What is the maximum price?",
        "default_table": "data",
        "schema": {
            "rows": 2000,
            "cols": 3,
            "columns": [
                {"name": "product", "dtype": "string"},
                {"name": "price", "dtype": "float64"},
                {"name": "date", "dtype": "datetime64[ns]"}
            ]
        },
        "plan": {
            "operation": "EXTREME",
            "table": "data",
            "extreme": "max",
            "by": "price",
            "columns": ["product", "price"],
            "limit": 1,
            "scalar": False,
            "chart": {"type": "table", "encodings": {}},
            "sql": "SELECT product, price FROM data ORDER BY price DESC LIMIT 1"
        }
    },
]

def _detect_topn(question: str) -> Optional[tuple[int, bool]]:
    """
    Detect TOP N patterns like 'top 5', 'bottom 10', 'first 3', 'last 7', etc.
    Returns (n, is_ascending) or None if no pattern detected.
    """
    q = question.lower()
    
    # Pattern: "top/bottom/first/last N" or "N top/bottom/first/last"
    import re
    patterns = [
        # "top 5", "bottom 10", etc.
        (r'\b(?:top|best|highest)\s+(\d+)', False),  # top N = descending
        (r'\b(?:bottom|worst|lowest)\s+(\d+)', True),  # bottom N = ascending  
        (r'\b(?:first)\s+(\d+)', False),  # first N = descending (usually)
        (r'\b(?:last)\s+(\d+)', True),   # last N = ascending (usually)
        
        # "5 top", "10 bottom", etc.
        (r'\b(\d+)\s+(?:top|best|highest)', False),  # N top
        (r'\b(\d+)\s+(?:bottom|worst|lowest)', True),  # N bottom
        (r'\b(\d+)\s+(?:first)', False),  # N first
        (r'\b(\d+)\s+(?:last)', True),   # N last
        
        # Handle "show me the top 5" or "give me top 10"
        (r'(?:show|give|find)\s+(?:me\s+)?(?:the\s+)?(?:top|best|highest)\s+(\d+)', False),
        (r'(?:show|give|find)\s+(?:me\s+)?(?:the\s+)?(?:bottom|worst|lowest)\s+(\d+)', True),
    ]
    
    for pattern, is_ascending in patterns:
        match = re.search(pattern, q)
        if match:
            try:
                n = int(match.group(1))
                if 1 <= n <= 100:  # reasonable bounds
                    return (n, is_ascending)
            except (ValueError, IndexError):
                continue
    
    return None


def _detect_grouping_column(question: str, columns: List[Dict[str, Any]]) -> Optional[str]:
    """
    Detect grouping patterns like 'by country', 'per state', 'each region', etc.
    Returns the best matching column name or None.
    """
    q = question.lower()
    
    # Look for grouping keywords
    group_patterns = [
        r'\bby\s+(\w+)',
        r'\bper\s+(\w+)', 
        r'\beach\s+(\w+)',
        r'\bfor\s+each\s+(\w+)',
        r'\bacross\s+(\w+)',
    ]
    
    col_names = [c["name"].lower() for c in columns]
    
    for pattern in group_patterns:
        import re
        matches = re.finditer(pattern, q)
        for match in matches:
            candidate = match.group(1)
            # Find best matching column name
            for col_dict in columns:
                col_name = col_dict["name"]
                if candidate in col_name.lower() or col_name.lower() in candidate:
                    # Prefer categorical/string columns for grouping
                    dtype = col_dict.get("dtype", "").lower()
                    if not _is_numeric_dtype(dtype):
                        return col_name
    
    return None

def _detect_time_aggregation(question: str, columns: List[Dict[str, Any]]) -> Optional[tuple[str, str]]:
    """
    Detect time-based aggregation patterns like 'monthly', 'yearly', 'quarterly', etc.
    Returns (time_column_name, frequency) or None.
    """
    q = question.lower()
    
    # Time frequency patterns
    time_freqs = {
        "daily": "D", "day": "D", "per day": "D",
        "weekly": "W", "week": "W", "per week": "W", 
        "monthly": "M", "month": "M", "per month": "M",
        "quarterly": "Q", "quarter": "Q", "per quarter": "Q",
        "yearly": "Y", "year": "Y", "annual": "Y", "per year": "Y"
    }
    
    # Look for time frequency keywords
    detected_freq = None
    for phrase, freq in time_freqs.items():
        if phrase in q:
            detected_freq = freq
            break
    
    if not detected_freq:
        return None
    
    # Find a date/time column
    time_cols = []
    for col_dict in columns:
        dtype = col_dict.get("dtype", "").lower()
        col_name = col_dict["name"].lower()
        
        # Check for datetime types or date-related column names
        if ("datetime" in dtype or "date" in dtype or "time" in dtype or 
            "date" in col_name or "time" in col_name or "created" in col_name or
            "updated" in col_name or "timestamp" in col_name):
            time_cols.append(col_dict["name"])
    
    if time_cols:
        # Prefer the first date column found
        return (time_cols[0], detected_freq)
    
    return None
def debug_fastpath(question: str, compact_schema: Dict[str, Any]) -> Dict[str, Any]:
    """Debug helper to understand what the fast-path logic is detecting."""
    q = (question or "").strip().lower()
    cols = compact_schema.get("columns", [])
    num_cols = [c["name"] for c in cols if _is_numeric_dtype(c.get("dtype", ""))]
    
    debug_info = {
        "question": question,
        "cleaned_question": q,
        "numeric_columns": num_cols,
        "metric_column_picked": _pick_metric_column(q, num_cols),
        "topn_detected": _detect_topn(q),
        "extreme_words_max_found": [w for w in _EXTREME_WORDS_MAX if w in q],
        "extreme_words_min_found": [w for w in _EXTREME_WORDS_MIN if w in q],
        "avg_words_found": [w for w in _AVG_WORDS if w in q],
        "has_number_before_extreme": _has_number_before_extreme_word(q),
        "grouping_column": _detect_grouping_column(q, cols),
        "time_aggregation": _detect_time_aggregation(q, cols),
    }
    
    return debug_info

def _has_number_before_extreme_word(question: str) -> bool:
    """Check if there's a number before extreme words (e.g., '5 top', '10 highest')."""
    q = question.lower()
    
    # Check for number + extreme word pattern
    import re
    patterns = [
        r'\b\d+\s+(?:top|bottom|highest|lowest|best|worst|maximum|minimum|max|min)',
        r'\b(?:top|bottom|highest|lowest|best|worst|maximum|minimum|max|min)\s+\d+',
    ]
    
    for pattern in patterns:
        if re.search(pattern, q):
            return True
    return False
