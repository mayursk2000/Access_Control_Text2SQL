"""demo_diversity.py — Subgroup Diversity Safe Query Repair Demo.

Second predicate demo. Same SafeCoarsen algorithm, completely different
safety guarantee. A department bucket is only safe to release if it
contains employees from at least d distinct seniority levels.

Run from the Scale-Ai-Demo root:
    python demo_diversity.py

Prerequisites:
    python -m safecoarsen.datasets.setup_demo_db   (run once to create demo.duckdb)
"""

import duckdb
from safecoarsen.rewriter import SQLRewriter, DFCPolicy, Resolution

from safecoarsen.paths import DATA_DIR

DB_PATH = str(DATA_DIR / "demo.duckdb")

AGENT_QUERY = """
    SELECT department, AVG(salary) AS avg_salary
    FROM compensation
    GROUP BY department
""".strip()

# Policy declares the predicate family by name
POLICY_STR = (
    "SOURCES compensation "
    "DIMENSION users "
    "HIERARCHY dept_hierarchy "
    "REPAIR COARSEN "
    "PREDICATE subgroup_diversity "
    "CONSTRAINT COUNT(DISTINCT compensation.seniority) >= MAX(users.d_threshold) "
    "ON FAIL KILL "
    "DESCRIPTION Subgroup diversity with SafeCoarsen coarsening"
)

ROLES = [
    ("Any mix   (d=1)", 1),
    ("Two levels (d=2)", 2),
    ("All levels (d=3)", 3),
]


# ---------------------------------------------------------------------------
# Family factories — seniority_by_dept captured once at startup
# ---------------------------------------------------------------------------

def build_sc_family(seniority_by_dept: dict):
    """Build the predicate family with seniority sets captured from DB."""

    def make_predicate(dim_values: dict):
        d = int(dim_values.get("d_threshold") or 1)
        def predicate(g):
            s = g.get("_seniority_set")
            if s is None:
                s = seniority_by_dept.get(g.get("value", ""), set())
            return len(s) >= d
        return predicate

    def make_merge(dim_values: dict):
        def merge(g1, g2):
            s1 = g1.get("_seniority_set") or seniority_by_dept.get(g1.get("value", ""), set())
            s2 = g2.get("_seniority_set") or seniority_by_dept.get(g2.get("value", ""), set())
            seniority_set = s1 | s2
            n1 = float(g1.get("n", 1) or 1)
            n2 = float(g2.get("n", 1) or 1)
            avg1 = float(g1.get("avg_salary", 0) or 0)
            avg2 = float(g2.get("avg_salary", 0) or 0)
            avg = round((avg1 * n1 + avg2 * n2) / (n1 + n2), 2) if (n1 + n2) > 0 else 0.0
            return {
                "value":          g2["value"],
                "_sc_agg_0":      len(seniority_set),
                "_seniority_set": seniority_set,
                "avg_salary":     avg,
                "n":              n1 + n2,
            }
        return merge

    def label(parent: str, children: list) -> str:
        return parent

    return make_predicate, make_merge, label


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def separator(char: str = "─", width: int = 72) -> str:
    return char * width


def print_results(rows: list[tuple], d: int) -> None:
    if not rows:
        print("  (no safe repair exists at this diversity level)")
        print(f"  No group or merged group contains {d} distinct seniority levels.")
        return
    for row in rows:
        print(f"  {str(row[0]):<28s}  ${float(row[1]):>10,.0f}")
    util = round(len(rows) / 6 * 100)
    print(f"\n  {len(rows)} groups  •  {util}% utility")


def print_rewritten_sql(rewriter, query: str) -> None:
    try:
        rewritten = rewriter.transform_query(query)
        print("\n  Rewritten SQL:")
        for line in rewritten.splitlines():
            print(f"    {line}")
    except Exception as e:
        print(f"\n  [could not show rewritten SQL: {e}]")


# ---------------------------------------------------------------------------
# Core demo runner
# ---------------------------------------------------------------------------

def run_demo() -> None:
    conn = duckdb.connect(DB_PATH)
    rewriter = SQLRewriter(conn=conn)

    # Query seniority sets once at startup — static data
    seniority_by_dept = {}
    for dept, levels in conn.execute("""
        SELECT department, LIST(DISTINCT seniority)
        FROM compensation
        GROUP BY department
    """).fetchall():
        seniority_by_dept[dept] = set(levels)

    # Build and register family once — d read from dim_values at query time
    make_predicate, make_merge, label = build_sc_family(seniority_by_dept)
    rewriter.register_sc_family(
        name      = "subgroup_diversity",
        predicate = make_predicate,
        merge     = make_merge,
        label     = label,
    )

    # Register policy once
    policy = DFCPolicy.from_policy_str(POLICY_STR)
    rewriter.register_policy(policy)

    print()
    print(separator("═"))
    print("  SafeCoarsen Demo — Subgroup Diversity Predicate")
    print(separator("═"))
    print("\n  Seniority distribution (derived from salary at seed time):")
    dist = conn.execute("""
        SELECT department, seniority, COUNT(*) AS n
        FROM compensation
        GROUP BY department, seniority
        ORDER BY department, seniority
    """).fetchall()
    current_dept = None
    for dept, seniority, n in dist:
        if dept != current_dept:
            print(f"\n  {dept}:")
            current_dept = dept
        print(f"    {seniority:<8s}  n={n:>3d}")

    print(f"\n  Agent query (unchanged across all levels):")
    print(f"    {AGENT_QUERY}")
    print()

    results_by_role: dict[str, list[tuple]] = {}

    for role_name, d in ROLES:
        print(separator())
        print(f"  Diversity requirement: {role_name}")
        print(separator())

        # Only update dimension table — no re-registration needed
        conn.execute("DELETE FROM users")
        conn.execute(
            "INSERT INTO users (k_threshold, d_threshold) VALUES (?, ?)", [1, d]
        )

        print_rewritten_sql(rewriter, AGENT_QUERY)

        print("\n  Results:")
        try:
            rows = rewriter.fetchall(AGENT_QUERY)
            rows = sorted(rows, key=lambda r: str(r[0]))
            print_results(rows, d)
            results_by_role[role_name] = rows
        except Exception as e:
            if "KILLing" in str(e):
                print(f"  (no safe repair exists at d={d})")
                print(f"  No group or merged group contains {d} distinct seniority levels.")
            else:
                print(f"  ERROR: {e}")
            results_by_role[role_name] = []

        print()

    print(separator("═"))
    print("  Side-by-Side — Same Query, Three Diversity Requirements")
    print(separator("═"))

    col_w = 32
    print("".join(f"  {role_name:<{col_w}}" for role_name, _ in ROLES))
    print("  " + ("─" * (col_w * len(ROLES))))

    max_rows = max(len(results_by_role.get(r, [])) for r, _ in ROLES)
    for i in range(max_rows):
        line = ""
        for role_name, _ in ROLES:
            rows = results_by_role.get(role_name, [])
            if i < len(rows):
                cell = f"{str(rows[i][0])[:18]:<18s}  ${float(rows[i][1]):>8,.0f}"
            else:
                cell = ""
            line += f"  {cell:<{col_w}}"
        print(line)

    print()
    print("".join(
        f"  {f'{len(results_by_role.get(r,[]))} groups':<{col_w}}"
        for r, _ in ROLES
    ))
    print()
    print("  Key insight: same algorithm, different safety guarantee.")
    print("  Contributor threshold asks: enough people?")
    print("  Subgroup diversity asks:    enough variety?")
    print("  SafeCoarsen doesn't know which one it's enforcing.")
    print()
    print(separator("═"))
    conn.close()


if __name__ == "__main__":
    run_demo()