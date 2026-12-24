"""Create an isolated, writable demo database for each visitor."""

from pathlib import Path

import duckdb


def create_demo_connection(db_path: str | Path) -> duckdb.DuckDBPyConnection:
    """Copy synthetic seed tables into memory without modifying the source file."""
    conn = duckdb.connect(":memory:")
    source = str(Path(db_path).resolve()).replace("'", "''")
    try:
        conn.execute(f"ATTACH '{source}' AS demo_seed (READ_ONLY)")
        for table in ("compensation", "dept_hierarchy", "users"):
            conn.execute(f"CREATE TABLE {table} AS SELECT * FROM demo_seed.{table}")
        conn.execute("DETACH demo_seed")
        conn.execute("SET enable_external_access = false")
        return conn
    except Exception:
        conn.close()
        raise
