"""demo_safecoarsen.py — Role-Adaptive Safe Query Repair Demo."""

import duckdb
from safecoarsen.rewriter import SQLRewriter, DFCPolicy, Resolution

from safecoarsen.paths import DATA_DIR

DB_PATH = str(DATA_DIR / "demo.duckdb")

AGENT_QUERY = """
    SELECT department, AVG(salary) AS avg_salary
    FROM compensation
    GROUP BY department
""".strip()

POLICY_STR = (
    "SOURCES compensation "
    "DIMENSION users "
    "HIERARCHY dept_hierarchy "
    "REPAIR COARSEN "
    "PREDICATE contributor_threshold "
    "CONSTRAINT COUNT(DISTINCT compensation.employee_id) >= MAX(users.k_threshold) "
    "ON FAIL KILL "
    "DESCRIPTION Contributor threshold with SafeCoarsen coarsening"
)

ROLES = [
    ("VP",        1),
    ("Associate", 5),
    ("Intern",    10),
]

def make_predicate(dim_values: dict):
    k = int(dim_values.get("k_threshold") or 1)
    return lambda g: (g.get("_sc_agg_0") or 0) >= k

def make_merge(dim_values: dict):
    def merge(g1, g2):
        c1 = g1.get("_sc_agg_0", 0) or 0
        c2 = g2.get("_sc_agg_0", 0) or 0
        total = c1 + c2
        s1 = float(g1.get("avg_salary", 0) or 0)
        s2 = float(g2.get("avg_salary", 0) or 0)
        avg = round((s1 * c1 + s2 * c2) / total, 2) if total > 0 else 0.0
        return {"value": g2["value"], "_sc_agg_0": total, "avg_salary": avg}
    return merge

def label(parent: str, children: list) -> str:
    return parent

def separator(char: str = "─", width: int = 72) -> str:
    return char * width

def print_results(rows: list[tuple], k: int) -> None:
    if not rows:
        print("  (no results)")
        return
    for dept, avg in rows:
        print(f"  {str(dept):<28s}  ${float(avg):>10,.0f}")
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

def run_demo() -> None:
    conn = duckdb.connect(DB_PATH)
    rewriter = SQLRewriter(conn=conn)

    # Register family once — no setattr anywhere
    rewriter.register_sc_family(
        name      = "contributor_threshold",
        predicate = make_predicate,
        merge     = make_merge,
        label     = label,
    )

    # Register policy once — predicate_family declared in policy string
    policy = DFCPolicy.from_policy_str(POLICY_STR)
    rewriter.register_policy(policy)

    print()
    print(separator("═"))
    print("  SafeCoarsen Demo — Role-Adaptive Safe Query Repair")
    print(separator("═"))
    print(f"\n  Agent query (unchanged across all roles):")
    print(f"    {AGENT_QUERY}")
    print()

    results_by_role: dict[str, list[tuple]] = {}

    for role, k in ROLES:
        print(separator())
        print(f"  Role: {role}  (k_threshold = {k})")
        print(separator())

        # Only update dimension table — no policy re-registration needed
        conn.execute("DELETE FROM users")
        conn.execute("INSERT INTO users (k_threshold) VALUES (?)", [k])

        print_rewritten_sql(rewriter, AGENT_QUERY)

        print("\n  Results:")
        try:
            rows = rewriter.fetchall(AGENT_QUERY)
            rows = sorted(rows, key=lambda r: str(r[0]))
            print_results(rows, k)
            results_by_role[role] = rows
        except Exception as e:
            print(f"  ERROR: {e}")
            results_by_role[role] = []

        print()

    print(separator("═"))
    print("  Side-by-Side Summary — Same Query, Three Safe Outputs")
    print(separator("═"))

    col_w = 32
    header = "".join(f"  {f'{role} (k={k})':<{col_w}}" for role, k in ROLES)
    print(header)
    print("  " + ("─" * (col_w * len(ROLES))))

    max_rows = max(len(results_by_role.get(r, [])) for r, _ in ROLES)
    for i in range(max_rows):
        line = ""
        for role, _ in ROLES:
            rows = results_by_role.get(role, [])
            if i < len(rows):
                dept, avg = rows[i]
                cell = f"{str(dept)[:18]:<18s}  ${float(avg):>8,.0f}"
            else:
                cell = ""
            line += f"  {cell:<{col_w}}"
        print(line)

    print()
    counts = "".join(
        f"  {f'{len(results_by_role.get(r,[]))} groups':<{col_w}}"
        for r, _ in ROLES
    )
    print(counts)
    print()
    print("  Key insight: no data is hidden. Every employee's salary")
    print("  contributes to some output bucket. The system preserves")
    print("  maximum granularity per role. The agent is unchanged.")
    print()
    print(separator("═"))
    conn.close()

if __name__ == "__main__":
    run_demo()