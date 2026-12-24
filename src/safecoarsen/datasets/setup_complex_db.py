"""setup_complex_db.py — Builds demo_complex.duckdb for failure-case demos.

A richer schema than demo.duckdb, designed to exhibit failure cases:
    - 13 departments
    - 4 divisions + 1 root (3-level hierarchy)
    - 2 singletons    -> any k > 1 leaks individually
    - 6 small teams   -> fail under k >= 5
    - 7 mono-seniority teams -> fail under d >= 2
    - 3 large teams   -> always safe
"""
from __future__ import annotations

import os
import random
import duckdb

from safecoarsen.paths import DATA_DIR

DB_PATH = str(DATA_DIR / "demo_complex.duckdb")
RANDOM_SEED = 17

# Department config: parent, headcount, salary range.
# Salary ranges are deliberately chosen so seniority bands fall as commented.
DEPT_CONFIG = {
    # Singletons -- leak under any k > 1
    "CEO Office":        {"parent": "Executive",         "count": 1,  "salary_range": (470_000, 500_000)},  # senior
    "Internal Audit":    {"parent": "Executive",         "count": 1,  "salary_range": (200_000, 220_000)},  # senior

    # Tiny teams -- leak under k >= 5
    "ML Infra":          {"parent": "Product Division",  "count": 2,  "salary_range": (170_000, 190_000)},  # all senior
    "Principals":        {"parent": "Executive",         "count": 3,  "salary_range": (210_000, 280_000)},  # all senior
    "Legal":             {"parent": "Business Division", "count": 3,  "salary_range": (135_000, 150_000)},  # all mid
    "Security":          {"parent": "Product Division",  "count": 4,  "salary_range": (145_000, 165_000)},  # mid + senior

    # Mid teams -- leak under k >= 10 only
    "Interns Program":   {"parent": "Operations",        "count": 6,  "salary_range": (55_000,  80_000)},   # all junior
    "Marketing":         {"parent": "Business Division", "count": 7,  "salary_range": (90_000,  128_000)},  # all junior
    "Finance":           {"parent": "Business Division", "count": 8,  "salary_range": (115_000, 140_000)},  # junior + mid
    "Customer Support":  {"parent": "Operations",        "count": 9,  "salary_range": (60_000,  95_000)},   # all junior

    # Large teams -- always pass headcount thresholds
    "Operations Core":   {"parent": "Operations",        "count": 20, "salary_range": (70_000,  105_000)},  # all junior
    "Sales":             {"parent": "Business Division", "count": 30, "salary_range": (90_000,  135_000)},  # junior + mid
    "Engineering":       {"parent": "Product Division",  "count": 50, "salary_range": (130_000, 160_000)},  # mid + senior
}

HIERARCHY = [
    ("CEO Office",        "Executive"),
    ("Internal Audit",    "Executive"),
    ("Principals",        "Executive"),
    ("ML Infra",          "Product Division"),
    ("Security",          "Product Division"),
    ("Engineering",       "Product Division"),
    ("Finance",           "Business Division"),
    ("Marketing",         "Business Division"),
    ("Legal",             "Business Division"),
    ("Sales",             "Business Division"),
    ("Customer Support",  "Operations"),
    ("Operations Core",   "Operations"),
    ("Interns Program",   "Operations"),
    ("Executive",         "Acme Corp"),
    ("Product Division",  "Acme Corp"),
    ("Business Division", "Acme Corp"),
    ("Operations",        "Acme Corp"),
    ("Acme Corp",         None),
]

SENIORITY_BANDS = [
    (0,       130_000, "junior"),
    (130_000, 155_000, "mid"),
    (155_000, float("inf"), "senior"),
]


def derive_seniority(salary: float) -> str:
    for low, high, band in SENIORITY_BANDS:
        if low <= salary < high:
            return band
    return "senior"


def build() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = duckdb.connect(DB_PATH)
    try:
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
        conn.execute("CREATE TABLE dept_hierarchy (node VARCHAR, parent VARCHAR)")
        conn.execute("CREATE TABLE users (k_threshold INTEGER, d_threshold INTEGER)")

        conn.executemany(
            "INSERT INTO dept_hierarchy (node, parent) VALUES (?, ?)",
            [(n, p) for n, p in HIERARCHY],
        )

        rng = random.Random(RANDOM_SEED)
        rows = []
        for dept, cfg in DEPT_CONFIG.items():
            low, high = cfg["salary_range"]
            prefix = "".join(c for c in dept if c.isalpha())[:3].upper()
            for i in range(1, cfg["count"] + 1):
                eid = f"{prefix}_{i:03d}"
                sal = round(rng.uniform(low, high), 2)
                sen = derive_seniority(sal)
                rows.append((eid, dept, sal, sen))
        conn.executemany(
            "INSERT INTO compensation (employee_id, department, salary, seniority) "
            "VALUES (?, ?, ?, ?)",
            rows,
        )

        total = sum(c["count"] for c in DEPT_CONFIG.values())
        print(f"  Built {DB_PATH}: {len(DEPT_CONFIG)} departments, {total} employees")
        print(f"  Hierarchy: {len(HIERARCHY)} edges (3 levels)")

        # Quick stats
        sizes = sorted(cfg["count"] for cfg in DEPT_CONFIG.values())
        print(f"  Dept sizes: {sizes}")
        mono = []
        for dept, levels in conn.execute(
            "SELECT department, LIST(DISTINCT seniority) FROM compensation GROUP BY department"
        ).fetchall():
            if len(levels) == 1:
                mono.append(f"{dept}({levels[0]})")
        print(f"  Mono-seniority depts: {len(mono)} -> {', '.join(mono)}")
    finally:
        conn.close()


if __name__ == "__main__":
    build()
