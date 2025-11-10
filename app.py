# app.py
# Streamlit UI + session state + rendering
# Drop-in entrypoint for: CSV/XLSX upload, profiling, NL Q&A via Gemini planner,
# execution via DuckDB/Pandas engines, and chart/table/KPI rendering.

from __future__ import annotations

import io
import json
import textwrap
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd
import streamlit as st

# ---- Optional imports from your helper modules (gracefully handled) ----
# Each try/except keeps the app usable even if the module is still empty.
try:
    from data_loader import load_file, profile_dataframe  # type: ignore
except Exception:
    load_file = None
    profile_dataframe = None

try:
    from engine_duckdb import register_tables, run_sql  # type: ignore
except Exception:
    register_tables = None
    run_sql = None

try:
    from engine_pandas import run_plan as pandas_run_plan  # type: ignore
except Exception:
    pandas_run_plan = None

try:
    from llm_planner import make_plan, repair_plan  # type: ignore
except Exception:
    make_plan = None
    repair_plan = None

try:
    from viz import render_chart  # type: ignore
except Exception:
    render_chart = None

try:
    from guards import enforce_limits, needs_clarification, build_constraints  # type: ignore
except Exception:
    enforce_limits = None
    needs_clarification = None
    build_constraints = None

try:
    from utils import hash_file, explain_plan  # type: ignore
except Exception:
    hash_file = None
    explain_plan = None


# Streamlit page config
st.set_page_config(
    page_title="Ask Your Data · Streamlit + Gemini",
    page_icon="📊",
    layout="wide",
)

# Optional: encourage dark theme styling via minimal CSS tweaks (works with Streamlit dark mode)
st.markdown(
    """
    <style>
    .kpi-card {padding:12px;border-radius:12px;border:1px solid rgba(250,250,250,0.08);}
    .sql-box {font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
              background: rgba(128,128,128,0.12); padding: 12px; border-radius: 8px; white-space: pre-wrap;}
    .muted {opacity: 0.8;}
    </style>
    """,
    unsafe_allow_html=True,
)

# Utilities (local fallbacks)
def _hash_file_local(upload: "UploadedFile") -> str:
    if hash_file:
        try:
            return hash_file(upload.getvalue())
        except Exception:
            pass
    # Simple fallback hash
    return str(abs(hash(upload.name + str(len(upload.getvalue())))))

def _basic_profile(df: pd.DataFrame) -> Dict[str, Any]:
    """Lightweight fallback profiling if data_loader.profile_dataframe is not ready."""
    info = {
        "rows": len(df),
        "cols": len(df.columns),
        "columns": [],
        "samples": df.head(5).to_dict(orient="records"),
        "null_pct": {},
    }
    for c in df.columns:
        info["columns"].append({"name": c, "dtype": str(df[c].dtype)})
        null_rate = float(df[c].isna().mean() * 100) if len(df) else 0.0
        info["null_pct"][c] = round(null_rate, 2)
    return info

def _explain_plan_local(plan: Dict[str, Any]) -> str:
    """Readable explanation if utils.explain_plan isn't implemented yet."""
    parts = []
    op = plan.get("operation")
    cols = plan.get("columns")
    group = plan.get("group_by")
    metrics = plan.get("metrics")
    filters = plan.get("filters")
    sort_by = plan.get("sort_by")
    limit = plan.get("limit")
    chart = plan.get("chart", {}).get("type")

    if op:
        parts.append(f"Operation: {op}")
    if cols:
        parts.append(f"Columns: {cols}")
    if group:
        parts.append(f"Group by: {group}")
    if metrics:
        parts.append(f"Metrics: {metrics}")
    if filters:
        parts.append(f"Filters: {filters}")
    if sort_by:
        parts.append(f"Sort by: {sort_by}")
    if limit:
        parts.append(f"Limit: {limit}")
    if chart:
        parts.append(f"Chart: {chart}")
    return " · ".join(parts) or "Received a plan."

def _render_chart_local(df: pd.DataFrame, chart_spec: Dict[str, Any]) -> None:
    """Fallback chart rendering if viz.render_chart isn't ready."""
    import altair as alt

    ctype = (chart_spec or {}).get("type", "table")
    enc = (chart_spec or {}).get("encodings", {})
    x = enc.get("x")
    y = enc.get("y")
    color = enc.get("color")

    try:
        if ctype == "bar" and x and y:
            chart = alt.Chart(df).mark_bar().encode(x=x, y=y, color=color)
            st.altair_chart(chart, use_container_width=True)
        elif ctype == "line" and x and y:
            chart = alt.Chart(df).mark_line().encode(x=x, y=y, color=color)
            st.altair_chart(chart, use_container_width=True)
        elif ctype == "scatter" and x and y:
            chart = alt.Chart(df).mark_circle().encode(x=x, y=y, color=color, tooltip=list(df.columns))
            st.altair_chart(chart, use_container_width=True)
        elif ctype == "hist" and x:
            chart = alt.Chart(df).mark_bar().encode(alt.X(x, bin=True), y='count()', color=color)
            st.altair_chart(chart, use_container_width=True)
        else:
            st.dataframe(df, use_container_width=True, hide_index=True)
    except Exception as e:
        st.info("Could not render chart with the given spec; showing table instead.")
        st.dataframe(df, use_container_width=True, hide_index=True)

def _enforce_limits_local(df: pd.DataFrame) -> Tuple[int, int]:
    """Return (max_rows, max_cols) limits."""
    if enforce_limits:
        try:
            lims = enforce_limits()
            return lims.get("max_rows", 50000), lims.get("max_cols", 100)
        except Exception:
            pass
    return (50000, 100)

def _build_constraints_local(schema: Dict[str, Any]) -> Dict[str, Any]:
    if build_constraints:
        try:
            return build_constraints(schema)
        except Exception:
            pass
    return {
        "row_cap": 50000,
        "no_select_star_without_limit": True,
        "allowed_charts": ["bar", "line", "scatter", "hist", "table"],
        "max_top_n": 50,
    }

def _needs_clarification_local(question: str, schema: Dict[str, Any]) -> Optional[str]:
    if needs_clarification:
        try:
            return needs_clarification(question, schema)
        except Exception:
            pass
    # Minimal heuristic: if no numeric columns and user asks for sum/avg/top
    if any(k in question.lower() for k in ["top", "sum", "avg", "average", "mean", "max", "min"]) and not schema.get("columns"):
        return "Which column should I use?"
    return None

# Cache helpers
@st.cache_data(show_spinner=False)
def _read_csv(file_bytes: bytes, **kwargs) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes), **kwargs)

@st.cache_data(show_spinner=False)
def _read_excel(file_bytes: bytes, sheet_name: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    xls = pd.ExcelFile(io.BytesIO(file_bytes))
    sheets = {}
    if sheet_name:
        sheets[sheet_name] = xls.parse(sheet_name)
    else:
        for s in xls.sheet_names:
            sheets[s] = xls.parse(s)
    return sheets

# Session state
def _init_state() -> None:
    if "dfs" not in st.session_state:
        st.session_state.dfs: Dict[str, pd.DataFrame] = {}
    if "active_table" not in st.session_state:
        st.session_state.active_table: Optional[str] = None
    if "profiles" not in st.session_state:
        st.session_state.profiles: Dict[str, Dict[str, Any]] = {}
    if "history" not in st.session_state:
        st.session_state.history: List[Dict[str, Any]] = []
    if "engine" not in st.session_state:
        st.session_state.engine = "DuckDB (SQL)"
    if "file_hash" not in st.session_state:
        st.session_state.file_hash = None

def _reset_session() -> None:
    st.session_state.dfs = {}
    st.session_state.active_table = None
    st.session_state.profiles = {}
    st.session_state.history = []
    st.session_state.file_hash = None

# UI: Sidebar
def sidebar() -> None:
    st.sidebar.header("📂 Data")
    uploaded = st.sidebar.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"], accept_multiple_files=False)

    if uploaded:
        file_bytes = uploaded.getvalue()
        fhash = _hash_file_local(uploaded)
        new_file = fhash != st.session_state.file_hash

        if new_file:
            # Reset on a truly new file
            _reset_session()
            st.session_state.file_hash = fhash

            if uploaded.name.lower().endswith((".xlsx", ".xls")):
                sheets = _read_excel(file_bytes)
                st.session_state.dfs = sheets
                # Pick first sheet by default
                st.session_state.active_table = next(iter(sheets.keys()))
            else:
                df = _read_csv(file_bytes)
                st.session_state.dfs = {"data": df}
                st.session_state.active_table = "data"

        # Sheet picker if multiple tables
        if len(st.session_state.dfs) > 1:
            st.session_state.active_table = st.sidebar.selectbox(
                "Select sheet / table",
                list(st.session_state.dfs.keys()),
                index=list(st.session_state.dfs.keys()).index(st.session_state.active_table or next(iter(st.session_state.dfs)))
            )

        st.sidebar.divider()
        st.sidebar.header("⚙️ Settings")
        st.session_state.engine = st.sidebar.radio(
            "Execution engine",
            ["DuckDB (SQL)", "Pandas"],
            index=0 if st.session_state.engine == "DuckDB (SQL)" else 1,
        )

        sample_n = st.sidebar.slider("Preview rows", min_value=5, max_value=50, value=10, step=5)
        st.session_state["preview_n"] = sample_n
        if st.sidebar.button("Start new session", use_container_width=True):
            _reset_session()

    else:
        st.sidebar.info("Upload a CSV/XLSX to begin.")

# UI: Dataset summary
def dataset_summary() -> Optional[Dict[str, Any]]:
    if not st.session_state.dfs or not st.session_state.active_table:
        return None

    df = st.session_state.dfs[st.session_state.active_table]
    st.subheader(f"Dataset · `{st.session_state.active_table}`")
    st.caption(f"{len(df):,} rows × {len(df.columns):,} columns")

    # Profile (cached in session)
    if st.session_state.active_table not in st.session_state.profiles:
        if profile_dataframe:
            try:
                prof = profile_dataframe(df)
            except Exception:
                prof = _basic_profile(df)
        else:
            prof = _basic_profile(df)
        st.session_state.profiles[st.session_state.active_table] = prof

    profile = st.session_state.profiles[st.session_state.active_table]

    # Quick facts
    cols_left, cols_right = st.columns([1, 2])
    with cols_left:
        st.markdown("**Columns**")
        st.write(pd.DataFrame(profile.get("columns", [])))
    with cols_right:
        st.markdown("**Sample rows**")
        n = st.session_state.get("preview_n", 10)
        st.dataframe(df.head(n), use_container_width=True, hide_index=True)

    with st.expander("Missing values (%)"):
        st.json(profile.get("null_pct", {}))

    return profile

# Orchestrate a single Q&A turn
def run_question(question: str, schema: Dict[str, Any]) -> None:
    if not question.strip():
        return
    if not st.session_state.dfs or not st.session_state.active_table:
        st.warning("Please upload data first.")
        return

    # 1) Clarification guard
    clarification = _needs_clarification_local(question, schema)
    if clarification:
        st.info(clarification)
        st.session_state.history.append({"role": "user", "content": question})
        st.session_state.history.append({"role": "assistant", "content": clarification})
        return

    # 2) Constraints / limits
    constraints = _build_constraints_local(schema)
    max_rows, max_cols = _enforce_limits_local(st.session_state.dfs[st.session_state.active_table])

    # 3) Call planner (Gemini) to get a structured plan (and optional SQL)
    with st.spinner("Thinking..."):
        plan: Optional[Dict[str, Any]] = None
        error: Optional[str] = None
        try:
            if make_plan:
                plan = make_plan(
                    question=question,
                    schema=schema,
                    samples=schema.get("samples", [])[:5],
                    constraints=constraints,
                )
            else:
                # Fallback naive plan if planner not ready
                # Try to show top 10 rows as default
                plan = {
                    "operation": "SELECT",
                    "columns": "*",
                    "limit": 10,
                    "chart": {"type": "table", "encodings": {}},
                    "sql": f"SELECT * FROM {st.session_state.active_table} LIMIT 10",
                }
        except Exception as e:
            plan = None
            error = f"Planner error: {e}"

    st.session_state.history.append({"role": "user", "content": question})
    if plan is None:
        st.error(error or "Could not generate a plan. Check llm_planner.make_plan implementation.")
        return

    # 4) Execute plan
    df_map = st.session_state.dfs
    engine = st.session_state.engine
    result_df: Optional[pd.DataFrame] = None
    scalar_value: Optional[Any] = None
    used_sql: Optional[str] = None
    exec_error: Optional[str] = None

    try:
        if engine == "DuckDB (SQL)":
            sql = plan.get("sql")
            if not sql:
                # If planner didn't provide SQL, we cannot run DuckDB mode
                raise ValueError("No SQL in plan; switch to Pandas engine or implement SQL in llm_planner.")
            if register_tables is None or run_sql is None:
                raise RuntimeError("engine_duckdb not implemented yet.")
            register_tables(df_map)  # user-implemented: register each df as a DuckDB table
            result = run_sql(sql)    # user-implemented: returns pd.DataFrame OR scalar
            used_sql = sql
        else:
            if pandas_run_plan is None:
                raise RuntimeError("engine_pandas not implemented yet.")
            result = pandas_run_plan(plan, df_map, active_table=st.session_state.active_table)

        # Normalize result to DataFrame or scalar
        if isinstance(result, pd.DataFrame):
            result_df = result
        elif isinstance(result, (list, tuple)) and len(result) == 2 and isinstance(result[0], pd.DataFrame):
            # (df, sql) pattern if your engine returns both
            result_df, used_sql = result  # type: ignore
        elif isinstance(result, (int, float, str)):
            scalar_value = result
        else:
            # Try to coerce
            try:
                result_df = pd.DataFrame(result)  # type: ignore
            except Exception:
                scalar_value = result

    except Exception as e:
        exec_error = str(e)
        # Attempt repair if planner and repair are available
        if repair_plan and make_plan and plan.get("sql"):
            with st.spinner("Auto-repairing the query..."):
                try:
                    repaired = repair_plan(
                        question=question,
                        bad_sql=plan.get("sql"),
                        error=exec_error,
                        schema=schema,
                        constraints=constraints,
                    )
                    if engine == "DuckDB (SQL)":
                        register_tables(df_map)
                        result = run_sql(repaired.get("sql"))
                        used_sql = repaired.get("sql")
                    else:
                        result = pandas_run_plan(repaired, df_map, active_table=st.session_state.active_table)
                    if isinstance(result, pd.DataFrame):
                        result_df = result
                        plan = repaired
                        exec_error = None
                    else:
                        try:
                            result_df = pd.DataFrame(result)  # type: ignore
                            plan = repaired
                            exec_error = None
                        except Exception:
                            pass
                except Exception as e2:
                    exec_error = f"{exec_error}\nRepair failed: {e2}"

    # 5) Render
    with st.container():
        st.markdown("#### Answer")
        # KPI if scalar
        if scalar_value is not None:
            st.markdown('<div class="kpi-card">', unsafe_allow_html=True)
            st.metric(label="Result", value=str(scalar_value))
            st.markdown('</div>', unsafe_allow_html=True)

        # Table / Chart if DataFrame
        if result_df is not None and len(result_df):
            # Enforce output limits
            if len(result_df) > max_rows:
                st.warning(f"Truncated rows to {max_rows} (had {len(result_df):,}).")
                result_df = result_df.head(max_rows)
            if result_df.shape[1] > max_cols:
                st.warning(f"Truncated columns to {max_cols} (had {result_df.shape[1]}).")
                result_df = result_df.iloc[:, :max_cols]

            # Chart rendering if requested
            chart_spec = plan.get("chart", {})
            if render_chart:
                try:
                    render_chart(result_df, chart_spec)
                except Exception:
                    _render_chart_local(result_df, chart_spec)
            else:
                _render_chart_local(result_df, chart_spec)

            with st.expander("View data table"):
                st.dataframe(result_df, use_container_width=True, hide_index=True)

            # Downloads
            csv_bytes = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download CSV",
                data=csv_bytes,
                file_name="result.csv",
                mime="text/csv",
                use_container_width=True,
            )

        if exec_error:
            st.error(exec_error)

        # Show SQL + Explanation
        cols = st.columns([1, 1])
        with cols[0]:
            if used_sql or plan.get("sql"):
                with st.expander("Show SQL"):
                    st.markdown(f'<div class="sql-box">{(used_sql or plan.get("sql"))}</div>', unsafe_allow_html=True)
        with cols[1]:
            expl = explain_plan(plan) if explain_plan else _explain_plan_local(plan)
            with st.expander("How this was computed"):
                st.write(expl)

    # 6) Save to history
    st.session_state.history.append(
        {
            "role": "assistant",
            "content": {
                "plan": plan,
                "used_sql": used_sql,
                "rows_returned": 0 if result_df is None else len(result_df),
                "scalar": scalar_value,
                "error": exec_error,
            },
        }
    )

# Main layout
def main():
    _init_state()
    st.title("📊 Ask Your Data")

    # Sidebar (upload + settings)
    sidebar()

    # If we have data, show summary
    profile = dataset_summary()

    st.divider()
    st.subheader("Chat with your data")

    if not st.session_state.dfs:
        st.info("Upload a CSV/XLSX from the sidebar to start asking questions.")
        return

    # Schema object for planner
    active_df = st.session_state.dfs[st.session_state.active_table]
    if profile is None:
        schema = _basic_profile(active_df)
    else:
        schema = profile

    # Chat input
    user_q = st.chat_input("Ask anything: e.g., 'Top 10 products by revenue in 2025 as a bar chart'")
    if user_q:
        run_question(user_q, schema)

    # History viewer (compact)
    with st.expander("History"):
        for turn in st.session_state.history:
            role = turn["role"]
            content = turn["content"]
            if role == "user":
                st.markdown(f"**You:** {content}")
            else:
                # assistant
                if isinstance(content, dict):
                    summary = {
                        "rows": content.get("rows_returned"),
                        "scalar": content.get("scalar"),
                        "error": content.get("error"),
                    }
                    st.markdown("**Assistant:**")
                    st.json(summary)
                else:
                    st.markdown(f"**Assistant:** {content}")

if __name__ == "__main__":
    main()
