"""setup_demo_db.py — Creates and seeds the DuckDB file for the SafeCoarsen demo.

Run once before the demo:
    python -m safecoarsen.datasets.setup_demo_db

Produces: demo.duckdb

What is hardcoded (admin decisions):
    - Table schemas
    - Org hierarchy (structural, declared by admin)
    - Department names and target headcounts
    - Salary ranges per department
    - Seniority bands (admin-defined thresholds)

What is derived (never hand-typed):
    - Individual employee rows — generated from DEPT_CONFIG
    - employee_id — auto-generated per department
    - seniority — derived from salary at seed time

What is NOT seeded:
    - users.k_threshold — runtime dimension for contributor threshold predicate
    - users.d_threshold — runtime dimension for subgroup diversity predicate
      Both are inserted by the demo scripts before each query run.
"""

import random
import duckdb
import os

# ---------------------------------------------------------------------------
# Configuration — admin declares this once
# ---------------------------------------------------------------------------

from safecoarsen.paths import DATA_DIR

DB_PATH = str(DATA_DIR / "demo.duckdb")

# Org hierarchy: node -> parent (None = root)
HIERARCHY = [
    ("Engineering",       "Product Division"),
    ("ML Infra",          "Product Division"),
    ("Security",          "Product Division"),
    ("Sales",             "Business Division"),
    ("Legal",             "Business Division"),
    ("Finance",           "Business Division"),
    ("Product Division",  "Acme Corp"),
    ("Business Division", "Acme Corp"),
    ("Acme Corp",         None),
]

# Department config: headcount + salary range
DEPT_CONFIG = {
    "Engineering":  {"parent": "Product Division",  "count": 50, "salary_range": (130_000, 160_000)},
    "ML Infra":     {"parent": "Product Division",  "count": 2,  "salary_range": (170_000, 190_000)},
    "Security":     {"parent": "Product Division",  "count": 4,  "salary_range": (145_000, 165_000)},
    "Sales":        {"parent": "Business Division", "count": 30, "salary_range": (90_000,  130_000)},
    "Legal":        {"parent": "Business Division", "count": 3,  "salary_range": (130_000, 150_000)},
    "Finance":      {"parent": "Business Division", "count": 8,  "salary_range": (115_000, 135_000)},
}

# Seniority bands — derived from salary, declared by admin
# junior  : salary <  130,000
# mid     : salary >= 130,000 and < 155,000
# senior  : salary >= 155,000
SENIORITY_BANDS = [
    (0,       130_000, "junior"),
    (130_000, 155_000, "mid"),
    (155_000, float("inf"), "senior"),
]

# Reproducible seed
RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def derive_seniority(salary: float) -> str:
    """Derive seniority band from salary. Never hardcoded per employee."""
    for low, high, band in SENIORITY_BANDS:
        if low <= salary < high:
            return band
    return "senior"


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def create_tables(conn: duckdb.DuckDBPyConnection) -> None:
    """Create all tables, dropping first if they already exist."""
    conn.execute("DROP TABLE IF EXISTS compensation")
    conn.execute("DROP TABLE IF EXISTS dept_hierarchy")
    conn.execute("DROP TABLE IF EXISTS users")

    conn.execute("""
        CREATE TABLE compensation (
            employee_id VARCHAR,
            department  VARCHAR,
            salary      DECIMAL(12, 2),
            seniority   VARCHAR
        )
    """)

    conn.execute("""
        CREATE TABLE dept_hierarchy (
            node   VARCHAR,
            parent VARCHAR
        )
    """)

    conn.execute("""
        CREATE TABLE users (
            k_threshold INTEGER,
            d_threshold INTEGER
        )
    """)


def seed_hierarchy(conn: duckdb.DuckDBPyConnection) -> None:
    """Insert hierarchy rows."""
    conn.executemany(
        "INSERT INTO dept_hierarchy (node, parent) VALUES (?, ?)",
        [(node, parent) for node, parent in HIERARCHY],
    )


def seed_compensation(conn: duckdb.DuckDBPyConnection) -> None:
    """Generate and insert employee rows from DEPT_CONFIG.
    Seniority is derived from salary — never hardcoded.
    """
    rng = random.Random(RANDOM_SEED)
    rows = []

    for dept, cfg in DEPT_CONFIG.items():
        low, high = cfg["salary_range"]
        prefix = dept.replace(" ", "")[:3].upper()

        for i in range(1, cfg["count"] + 1):
            employee_id = f"{prefix}_{i:03d}"
            salary      = round(rng.uniform(low, high), 2)
            seniority   = derive_seniority(salary)
            rows.append((employee_id, dept, salary, seniority))

    conn.executemany(
        "INSERT INTO compensation (employee_id, department, salary, seniority) VALUES (?, ?, ?, ?)",
        rows,
    )


def verify(conn: duckdb.DuckDBPyConnection) -> None:
    """Print a quick sanity check."""
    print("\ncompensation — rows per department:")
    rows = conn.execute("""
        SELECT department, COUNT(*) AS n, ROUND(AVG(salary), 0) AS avg_salary
        FROM compensation
        GROUP BY department
        ORDER BY department
    """).fetchall()
    for dept, n, avg in rows:
        print(f"  {dept:<20s}  n={n:>3d}  avg_salary=${avg:>10,.0f}")

    print("\ncompensation — seniority distribution per department:")
    rows = conn.execute("""
        SELECT department, seniority, COUNT(*) AS n
        FROM compensation
        GROUP BY department, seniority
        ORDER BY department, seniority
    """).fetchall()
    for dept, seniority, n in rows:
        print(f"  {dept:<20s}  {seniority:<8s}  n={n:>3d}")

    print("\ndept_hierarchy:")
    rows = conn.execute(
        "SELECT node, parent FROM dept_hierarchy ORDER BY parent NULLS LAST, node"
    ).fetchall()
    for node, parent in rows:
        print(f"  {node:<25s} -> {parent or 'ROOT'}")

    print("\nusers table: empty (k_threshold and d_threshold set at runtime)")
    n = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    print(f"  rows: {n}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print(f"Removed existing {DB_PATH}")

    conn = duckdb.connect(DB_PATH)
    try:
        create_tables(conn)
        print("Tables created.")

        seed_hierarchy(conn)
        print(f"Hierarchy seeded: {len(HIERARCHY)} rows.")

        seed_compensation(conn)
        total = sum(cfg["count"] for cfg in DEPT_CONFIG.values())
        print(f"Compensation seeded: {total} employees (with seniority derived from salary).")

        verify(conn)
        print(f"\nDone. Database written to: {DB_PATH}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()