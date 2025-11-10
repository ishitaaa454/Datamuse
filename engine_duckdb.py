# engine_duckdb.py
# Simple DuckDB engine for executing SQL queries against uploaded dataframes.

from __future__ import annotations

import duckdb
import os
import pandas as pd
from typing import Dict, Any, Optional, Union

_CONN: Optional[duckdb.DuckDBPyConnection] = None


def _ensure_conn() -> duckdb.DuckDBPyConnection:
    """Create or reuse a shared in-memory DuckDB connection."""
    global _CONN
    if _CONN is None:
        _CONN = duckdb.connect(database=":memory:")
        threads = max(2, (os.cpu_count() or 2))
        try:
            _CONN.execute(f"PRAGMA threads={threads}")
        except Exception:
            pass  # ignore unsupported PRAGMA
        try:
            _CONN.execute("PRAGMA disable_progress_bar")
        except Exception:
            pass
        try:
            _CONN.execute("PRAGMA temp_directory=''")
        except Exception:
            pass
    return _CONN


def register_tables(df_map: Dict[str, pd.DataFrame]) -> Dict[str, str]:
    """
    Register each uploaded DataFrame as a temporary table in DuckDB.
    Returns a mapping of logical name → DuckDB view name.
    """
    conn = _ensure_conn()
    registered = {}
    for name, df in df_map.items():
        safe_name = name.replace(" ", "_").lower()
        conn.register(safe_name, df)
        registered[name] = safe_name
    return registered


def run_sql(sql: str) -> Union[pd.DataFrame, Any]:
    """Run a SQL query against the shared DuckDB connection."""
    conn = _ensure_conn()
    if not sql or not sql.strip():
        raise ValueError("Empty SQL query.")
    try:
        return conn.execute(sql).fetchdf()
    except Exception as e:
        raise RuntimeError(str(e))
