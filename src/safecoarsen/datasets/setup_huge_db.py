"""setup_huge_db.py — Builds demo_huge.duckdb for the large-scale eval.

90 departments, ~2100 employees, 4-level hierarchy:
    root (Acme Corp)
        -> 8 divisions
            -> 28 groups
                -> 90 departments

Designed with intentional edge cases:
    - 4 C-suite singletons
    - ~12 tiny depts (n <= 5)
    - ~30 mono-seniority depts (engineered via salary range)
    - tail of large depts (n >= 100) that pass any reasonable threshold
"""
from __future__ import annotations

import os
import random
import duckdb

from safecoarsen.paths import DATA_DIR

DB_PATH = str(DATA_DIR / "demo_huge.duckdb")
RANDOM_SEED = 91

# (division, group, dept, count, salary_low, salary_high)
DEPT_DATA: list[tuple[str, str, str, int, int, int]] = [
    # ENGINEERING DIVISION
    ("Engineering Division", "Platform Group",   "Compute Infra",      150, 140_000, 165_000),
    ("Engineering Division", "Platform Group",   "Storage",            100, 135_000, 160_000),
    ("Engineering Division", "Platform Group",   "Networking",          45, 130_000, 155_000),
    ("Engineering Division", "Platform Group",   "Database Systems",    35, 145_000, 175_000),

    ("Engineering Division", "Product Group",    "Backend Services",   250, 130_000, 160_000),
    ("Engineering Division", "Product Group",    "Frontend Web",       180, 125_000, 150_000),
    ("Engineering Division", "Product Group",    "Mobile iOS",         100, 130_000, 155_000),
    ("Engineering Division", "Product Group",    "Mobile Android",     100, 130_000, 155_000),
    ("Engineering Division", "Product Group",    "ML Apps",             30, 145_000, 180_000),

    ("Engineering Division", "Research Group",   "Applied ML",          25, 150_000, 200_000),
    ("Engineering Division", "Research Group",   "Theory",               5, 180_000, 220_000),  # tiny + all senior
    ("Engineering Division", "Research Group",   "Quantum Lab",          2, 200_000, 250_000),  # tiny + all senior
    ("Engineering Division", "Research Group",   "Crypto",               8, 175_000, 215_000),  # all senior

    ("Engineering Division", "Security Group",   "AppSec",              22, 140_000, 170_000),
    ("Engineering Division", "Security Group",   "InfraSec",            18, 145_000, 175_000),
    ("Engineering Division", "Security Group",   "Threat Intel",         6, 160_000, 195_000),  # all senior
    ("Engineering Division", "Security Group",   "Red Team",             4, 165_000, 200_000),  # tiny + all senior

    ("Engineering Division", "Developer Tools",  "CI/CD",               15, 135_000, 160_000),
    ("Engineering Division", "Developer Tools",  "IDE Platform",        12, 130_000, 155_000),
    ("Engineering Division", "Developer Tools",  "Internal Tooling",    10, 130_000, 155_000),

    # SALES DIVISION
    ("Sales Division",       "Enterprise Sales", "Strategic Accounts",  50, 130_000, 200_000),
    ("Sales Division",       "Enterprise Sales", "Mid-Market",          70, 110_000, 160_000),
    ("Sales Division",       "Enterprise Sales", "SMB",                200,  80_000, 128_000),  # all junior
    ("Sales Division",       "Enterprise Sales", "Inside Sales",        60,  70_000, 110_000),  # all junior

    ("Sales Division",       "Channel Sales",    "Partners",            25, 100_000, 140_000),
    ("Sales Division",       "Channel Sales",    "Resellers",           35,  90_000, 128_000),  # all junior
    ("Sales Division",       "Channel Sales",    "OEM",                 15, 110_000, 145_000),

    ("Sales Division",       "Customer Success", "Onboarding",          40,  75_000, 110_000),  # all junior
    ("Sales Division",       "Customer Success", "Renewals",            45,  80_000, 115_000),  # all junior
    ("Sales Division",       "Customer Success", "VIP Accounts",         8, 130_000, 160_000),  # tiny
    ("Sales Division",       "Customer Success", "Implementation",      30, 100_000, 135_000),

    ("Sales Division",       "Sales Ops",        "Forecasting",         12, 110_000, 140_000),
    ("Sales Division",       "Sales Ops",        "Compensation",         8, 100_000, 135_000),
    ("Sales Division",       "Sales Ops",        "Tools & Enablement",  10, 115_000, 145_000),

    # MARKETING DIVISION
    ("Marketing Division",   "Brand",            "Creative",            18,  90_000, 128_000),  # all junior
    ("Marketing Division",   "Brand",            "Design",              14,  95_000, 128_000),  # all junior
    ("Marketing Division",   "Brand",            "Content",             22,  80_000, 120_000),  # all junior
    ("Marketing Division",   "Brand",            "Social",              10,  75_000, 110_000),  # all junior

    ("Marketing Division",   "Demand Gen",       "Paid Acquisition",    28, 100_000, 140_000),
    ("Marketing Division",   "Demand Gen",       "SEO",                 12,  85_000, 125_000),  # all junior
    ("Marketing Division",   "Demand Gen",       "Events",              10,  80_000, 115_000),  # all junior
    ("Marketing Division",   "Demand Gen",       "Email",                8,  75_000, 110_000),  # all junior

    ("Marketing Division",   "Product Marketing","Positioning",          6, 110_000, 150_000),
    ("Marketing Division",   "Product Marketing","Analyst Relations",    3, 125_000, 160_000),  # tiny
    ("Marketing Division",   "Product Marketing","Competitive Intel",    5, 110_000, 145_000),  # tiny

    # OPERATIONS DIVISION
    ("Operations Division",  "Customer Support", "Tier 1 Support",     300,  50_000,  78_000),  # all junior
    ("Operations Division",  "Customer Support", "Tier 2 Support",     150,  70_000, 100_000),  # all junior
    ("Operations Division",  "Customer Support", "Escalations",         25,  90_000, 120_000),  # all junior
    ("Operations Division",  "Customer Support", "Quality Assurance",   18,  75_000, 105_000),  # all junior

    ("Operations Division",  "Logistics",        "Fulfillment",        120,  55_000,  78_000),  # all junior
    ("Operations Division",  "Logistics",        "Warehousing",         50,  50_000,  75_000),  # all junior
    ("Operations Division",  "Logistics",        "Shipping",            40,  55_000,  78_000),  # all junior

    ("Operations Division",  "IT Operations",    "Help Desk",           35,  70_000, 100_000),  # all junior
    ("Operations Division",  "IT Operations",    "Corp Engineering",    22, 110_000, 145_000),
    ("Operations Division",  "IT Operations",    "Infra Ops",           18, 120_000, 155_000),
    ("Operations Division",  "IT Operations",    "Security Ops",        12, 125_000, 160_000),

    # FINANCE DIVISION
    ("Finance Division",     "Accounting",       "AP/AR",               28,  75_000, 105_000),  # all junior
    ("Finance Division",     "Accounting",       "Payroll",             10,  80_000, 110_000),  # all junior
    ("Finance Division",     "Accounting",       "Tax",                  8, 110_000, 150_000),
    ("Finance Division",     "Accounting",       "Reporting",           12,  95_000, 128_000),  # all junior

    ("Finance Division",     "FP&A",             "Corporate FP&A",      14, 120_000, 165_000),
    ("Finance Division",     "FP&A",             "Business Partners",   18, 115_000, 155_000),

    ("Finance Division",     "Treasury",         "Cash Mgmt",            6, 130_000, 165_000),
    ("Finance Division",     "Treasury",         "Investments",          4, 145_000, 195_000),  # tiny

    # LEGAL DIVISION
    ("Legal Division",       "Corporate Legal",  "Securities",           4, 200_000, 280_000),  # tiny + all senior
    ("Legal Division",       "Corporate Legal",  "Commercial",          14, 165_000, 220_000),  # all senior
    ("Legal Division",       "Corporate Legal",  "M&A",                  3, 220_000, 320_000),  # tiny + all senior
    ("Legal Division",       "Corporate Legal",  "Litigation",           8, 180_000, 240_000),  # all senior

    ("Legal Division",       "Compliance",       "Privacy",              7, 140_000, 180_000),
    ("Legal Division",       "Compliance",       "Regulatory",           9, 135_000, 175_000),
    ("Legal Division",       "Compliance",       "Ethics",               4, 155_000, 185_000),  # tiny + all senior

    ("Legal Division",       "IP",               "Patents",              6, 170_000, 220_000),  # all senior
    ("Legal Division",       "IP",               "Trademarks",           4, 145_000, 175_000),  # tiny

    # HR DIVISION
    ("HR Division",          "Talent Acquisition","Recruiting",         25,  90_000, 125_000),  # all junior
    ("HR Division",          "Talent Acquisition","University Relations", 8,  80_000, 110_000), # all junior
    ("HR Division",          "Talent Acquisition","Sourcing",           12,  75_000, 110_000),  # all junior

    ("HR Division",          "People Ops",       "Onboarding HR",       12,  80_000, 115_000),  # all junior
    ("HR Division",          "People Ops",       "Benefits",            14,  85_000, 120_000),  # all junior
    ("HR Division",          "People Ops",       "Compensation Programs",8, 100_000, 135_000),

    ("HR Division",          "L&D",              "Programs",            10,  85_000, 120_000),  # all junior
    ("HR Division",          "L&D",              "Coaching",             6,  90_000, 128_000),  # all junior
    ("HR Division",          "L&D",              "Internal Comms",       5,  80_000, 115_000),  # all junior + tiny

    # EXECUTIVE OFFICE
    ("Executive Office",     "C-Suite",          "CEO Office",           1, 600_000, 700_000),  # singleton + senior
    ("Executive Office",     "C-Suite",          "COO Office",           1, 480_000, 550_000),  # singleton + senior
    ("Executive Office",     "C-Suite",          "CFO Office",           1, 460_000, 530_000),  # singleton + senior
    ("Executive Office",     "C-Suite",          "CTO Office",           1, 480_000, 550_000),  # singleton + senior

    ("Executive Office",     "Strategy",         "Corporate Strategy",  10, 175_000, 230_000),  # all senior
    ("Executive Office",     "Strategy",         "Strategic Initiatives",6, 165_000, 215_000),  # all senior

    ("Executive Office",     "Internal",         "Internal Audit",       8, 145_000, 195_000),
    ("Executive Office",     "Internal",         "Board Affairs",        2, 200_000, 260_000),  # tiny + all senior
]

ROOT = "Acme Corp"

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


def build_hierarchy() -> list[tuple[str, str | None]]:
    edges: set[tuple[str, str | None]] = set()
    divisions = set()
    groups = set()
    for div, grp, dept, *_ in DEPT_DATA:
        edges.add((dept, grp))
        edges.add((grp, div))
        edges.add((div, ROOT))
        divisions.add(div)
        groups.add(grp)
    edges.add((ROOT, None))
    return list(edges)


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

        edges = build_hierarchy()
        conn.executemany(
            "INSERT INTO dept_hierarchy (node, parent) VALUES (?, ?)", edges
        )

        rng = random.Random(RANDOM_SEED)
        rows = []
        eid_counter = 0
        for div, grp, dept, count, low, high in DEPT_DATA:
            prefix = "".join(c for c in dept if c.isalnum())[:4].upper()
            for i in range(1, count + 1):
                eid_counter += 1
                eid = f"{prefix}_{i:04d}_{eid_counter:05d}"
                sal = round(rng.uniform(low, high), 2)
                sen = derive_seniority(sal)
                rows.append((eid, dept, sal, sen))
        conn.executemany(
            "INSERT INTO compensation (employee_id, department, salary, seniority) "
            "VALUES (?, ?, ?, ?)",
            rows,
        )

        n_dept = len(DEPT_DATA)
        n_grp = len({g for _, g, *_ in DEPT_DATA})
        n_div = len({d for d, *_ in DEPT_DATA})
        total = sum(r[3] for r in DEPT_DATA)
        print(f"  Built {DB_PATH}: {n_dept} departments, {n_grp} groups, "
              f"{n_div} divisions, {total} employees")

        sizes = sorted(r[3] for r in DEPT_DATA)
        print(f"  Dept-size distribution:")
        print(f"    n=1:        {sum(1 for s in sizes if s == 1):>3d}")
        print(f"    n in 2-5:   {sum(1 for s in sizes if 2 <= s <= 5):>3d}")
        print(f"    n in 6-10:  {sum(1 for s in sizes if 6 <= s <= 10):>3d}")
        print(f"    n in 11-25: {sum(1 for s in sizes if 11 <= s <= 25):>3d}")
        print(f"    n in 26-50: {sum(1 for s in sizes if 26 <= s <= 50):>3d}")
        print(f"    n in 51-100:{sum(1 for s in sizes if 51 <= s <= 100):>3d}")
        print(f"    n > 100:    {sum(1 for s in sizes if s > 100):>3d}")

        mono = []
        for dept, levels in conn.execute(
            "SELECT department, LIST(DISTINCT seniority) "
            "FROM compensation GROUP BY department"
        ).fetchall():
            if len(levels) == 1:
                mono.append((dept, levels[0]))
        print(f"  Mono-seniority depts: {len(mono)} of {n_dept}")
    finally:
        conn.close()


if __name__ == "__main__":
    build()
