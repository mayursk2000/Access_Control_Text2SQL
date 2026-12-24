"""demo_unified.py — SafeCoarsen Unified Live Demo.

Three-act scripted walkthrough followed by interactive Q&A.

Act 1 — Contributor Threshold: same query, three roles, three safe outputs.
Act 2 — Subgroup Diversity:    same query, three diversity levels, three outputs.
Act 3 — Side-by-Side:         same role, same query, two predicates, different coarsening.
Interactive — open Q&A with live role/predicate switching.

Run from the Scale-Ai-Demo root:
    python demo_unified.py

Prerequisites:
    python -m safecoarsen.datasets.setup_demo_db   (run once)
    OPENAI_API_KEY env var set
"""

import os
import sys
import duckdb

from dotenv import load_dotenv
from safecoarsen.paths import ENV_FILE
load_dotenv(ENV_FILE)

from safecoarsen.rewriter import SQLRewriter, DFCPolicy

from safecoarsen.paths import DATA_DIR

DB_PATH = str(DATA_DIR / "demo.duckdb")

AGENT_QUERY = "SELECT department, AVG(salary) AS avg_salary FROM compensation GROUP BY department"

# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

POLICY_CONTRIBUTOR = (
    "SOURCES compensation "
    "DIMENSION users "
    "HIERARCHY dept_hierarchy "
    "REPAIR COARSEN "
    "PREDICATE contributor_threshold "
    "CONSTRAINT COUNT(DISTINCT compensation.employee_id) >= MAX(users.k_threshold) "
    "ON FAIL KILL "
    "DESCRIPTION Contributor threshold with SafeCoarsen coarsening"
)

POLICY_DIVERSITY = (
    "SOURCES compensation "
    "DIMENSION users "
    "HIERARCHY dept_hierarchy "
    "REPAIR COARSEN "
    "PREDICATE subgroup_diversity "
    "CONSTRAINT COUNT(DISTINCT compensation.seniority) >= MAX(users.d_threshold) "
    "ON FAIL KILL "
    "DESCRIPTION Subgroup diversity with SafeCoarsen coarsening"
)

POLICIES = {"contributor": POLICY_CONTRIBUTOR, "diversity": POLICY_DIVERSITY}

ROLES      = ["vp", "associate", "intern"]
ROLE_K     = {"vp": 1, "associate": 5, "intern": 10}
PREDICATES = ["contributor", "diversity"]

# ---------------------------------------------------------------------------
# Contributor family
# ---------------------------------------------------------------------------

def _make_predicate(dim_values: dict):
    k = int(dim_values.get("k_threshold") or 1)
    return lambda g: (g.get("_sc_agg_0") or 0) >= k

def _make_merge(dim_values: dict):
    def merge(g1, g2):
        c1 = g1.get("_sc_agg_0", 0) or 0
        c2 = g2.get("_sc_agg_0", 0) or 0
        total = c1 + c2
        s1 = float(g1.get("avg_salary", 0) or 0)
        s2 = float(g2.get("avg_salary", 0) or 0)
        avg = round((s1 * c1 + s2 * c2) / total, 2) if total > 0 else 0.0
        return {"value": g2["value"], "_sc_agg_0": total, "avg_salary": avg}
    return merge

def _label(parent, children): return parent

# ---------------------------------------------------------------------------
# Diversity family
# ---------------------------------------------------------------------------

def _build_diversity_family(seniority_by_dept: dict):
    def make_predicate(dim_values: dict):
        d = int(dim_values.get("d_threshold") or 1)
        def predicate(g):
            s = g.get("_seniority_set") or seniority_by_dept.get(g.get("value", ""), set())
            return len(s) >= d
        return predicate

    def make_merge(dim_values: dict):
        def merge(g1, g2):
            s1 = g1.get("_seniority_set") or seniority_by_dept.get(g1.get("value", ""), set())
            s2 = g2.get("_seniority_set") or seniority_by_dept.get(g2.get("value", ""), set())
            ss = s1 | s2
            n1 = float(g1.get("n", 1) or 1)
            n2 = float(g2.get("n", 1) or 1)
            a1 = float(g1.get("avg_salary", 0) or 0)
            a2 = float(g2.get("avg_salary", 0) or 0)
            avg = round((a1*n1 + a2*n2)/(n1+n2), 2) if (n1+n2) > 0 else 0.0
            return {"value": g2["value"], "_sc_agg_0": len(ss),
                    "_seniority_set": ss, "avg_salary": avg, "n": n1+n2}
        return merge

    return make_predicate, make_merge, _label

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sep(char="─", width=72): return char * width

def pause():
    sys.stdout.write("\n  [ Press Enter to continue... ]\n")
    sys.stdout.flush()
    sys.stdin.readline()

def print_results(rows, n_total=6):
    if not rows:
        print("  (no safe output at this level)")
        return
    for row in rows:
        dept, avg = row[0], row[1]
        print(f"  {str(dept):<28s}  ${float(avg):>10,.0f}")
    util = round(len(rows) / n_total * 100)
    print(f"\n  {len(rows)} groups  •  {util}% utility preserved")

def print_rewritten_sql(rewriter, query):
    try:
        rewritten = rewriter.transform_query(query)
        print("\n  Rewritten SQL:")
        for line in rewritten.splitlines():
            print(f"    {line}")
    except Exception as e:
        print(f"\n  [could not show rewritten SQL: {e}]")

def set_dim(conn, k=1, d=1):
    conn.execute("DELETE FROM users")
    conn.execute("INSERT INTO users (k_threshold, d_threshold) VALUES (?, ?)", [k, d])

def swap_policy(rewriter, name):
    for p in rewriter.get_dfc_policies():
        rewriter.delete_policy(sources=p.sources, constraint=p.constraint, on_fail=p.on_fail)
    rewriter.register_policy(DFCPolicy.from_policy_str(POLICIES[name]))

# ---------------------------------------------------------------------------
# Act 1 — Contributor threshold, role-adaptive
# ---------------------------------------------------------------------------

def act1(conn, rewriter):
    print()
    print(sep("═"))
    print("  ACT 1 — Contributor Threshold")
    print("  Same query. Same agent. Three roles. Three safe outputs.")
    print(sep("═"))
    print(f"\n  Query: {AGENT_QUERY}\n")

    swap_policy(rewriter, "contributor")

    act1_roles = [("VP", 1), ("Associate", 5), ("Intern", 10)]
    results = {}

    for role, k in act1_roles:
        print(sep())
        print(f"  Role: {role}  (k ≥ {k} contributors per group)")
        print(sep())
        set_dim(conn, k=k, d=1)
        print_rewritten_sql(rewriter, AGENT_QUERY)
        print("\n  Results:")
        try:
            rows = sorted(rewriter.fetchall(AGENT_QUERY), key=lambda r: str(r[0]))
            print_results(rows)
            results[role] = rows
        except Exception as e:
            print(f"  ERROR: {e}")
            results[role] = []
        print()

    # Side-by-side for act 1
    print(sep("═"))
    print("  Side-by-Side — Contributor Threshold")
    print(sep("═"))
    col_w = 32
    print("".join(f"  {f'{r} (k={k})':<{col_w}}" for r, k in act1_roles))
    print("  " + "─" * (col_w * 3))
    max_rows = max(len(results.get(r, [])) for r, _ in act1_roles)
    for i in range(max_rows):
        line = ""
        for role, _ in act1_roles:
            rows = results.get(role, [])
            cell = f"{str(rows[i][0])[:18]:<18s}  ${float(rows[i][1]):>8,.0f}" if i < len(rows) else ""
            line += f"  {cell:<{col_w}}"
        print(line)
    print()
    print("".join(f"  {f'{len(results.get(r,[]))} groups':<{col_w}}" for r, _ in act1_roles))
    print()
    print("  The agent never saw any of this. It just generated SQL.")
    print("  SafeCoarsen intercepted, coarsened, and returned safe output.")
    print()
    print(sep("═"))

    pause()
    return results

# ---------------------------------------------------------------------------
# Act 2 — Diversity predicate, varying d
# ---------------------------------------------------------------------------

def act2(conn, rewriter):
    print()
    print(sep("═"))
    print("  ACT 2 — Subgroup Diversity Predicate")
    print("  Same query. Same algorithm. Different safety guarantee.")
    print("  A group is safe only if it contains ≥ d distinct seniority levels.")
    print(sep("═"))
    print(f"\n  Query: {AGENT_QUERY}\n")

    # Show seniority distribution
    print("  Seniority distribution:")
    dist = conn.execute("""
        SELECT department, seniority, COUNT(*) AS n
        FROM compensation GROUP BY department, seniority
        ORDER BY department, seniority
    """).fetchall()
    current = None
    for dept, seniority, n in dist:
        if dept != current:
            print(f"\n    {dept}:")
            current = dept
        print(f"      {seniority:<8s}  n={n:>3d}")
    print()

    swap_policy(rewriter, "diversity")

    act2_levels = [("Any mix   (d=1)", 1), ("Two levels (d=2)", 2), ("All levels (d=3)", 3)]
    results = {}

    for level_name, d in act2_levels:
        print(sep())
        print(f"  Diversity requirement: {level_name}")
        print(sep())
        set_dim(conn, k=1, d=d)
        print_rewritten_sql(rewriter, AGENT_QUERY)
        print("\n  Results:")
        try:
            rows = sorted(rewriter.fetchall(AGENT_QUERY), key=lambda r: str(r[0]))
            rows = [r for r in rows if str(r[0]) != "__suppressed__"]
            print_results(rows)
            results[level_name] = rows
        except Exception as e:
            if "KILLing" in str(e):
                print(f"  (no safe repair at d={d} — no group has {d} seniority levels)")
            else:
                print(f"  ERROR: {e}")
            results[level_name] = []
        print()

    # Side-by-side for act 2
    print(sep("═"))
    print("  Side-by-Side — Subgroup Diversity")
    print(sep("═"))
    col_w = 32
    print("".join(f"  {name:<{col_w}}" for name, _ in act2_levels))
    print("  " + "─" * (col_w * 3))
    max_rows = max(len(results.get(n, [])) for n, _ in act2_levels)
    for i in range(max_rows):
        line = ""
        for name, _ in act2_levels:
            rows = results.get(name, [])
            cell = f"{str(rows[i][0])[:18]:<18s}  ${float(rows[i][1]):>8,.0f}" if i < len(rows) else ""
            line += f"  {cell:<{col_w}}"
        print(line)
    print()
    print("".join(f"  {f'{len(results.get(n,[]))} groups':<{col_w}}" for n, _ in act2_levels))
    print()
    print("  Same SafeCoarsen algorithm. Zero changes to the rewriter.")
    print("  Only the predicate changed.")
    print()
    print(sep("═"))

    pause()
    return results

# ---------------------------------------------------------------------------
# Act 3 — Side-by-side: contributor vs diversity, same role
# ---------------------------------------------------------------------------

def act3(conn, rewriter):
    print()
    print(sep("═"))
    print("  ACT 3 — The Key Claim")
    print("  Same role. Same query. Two predicates. Different coarsening.")
    print(sep("═"))
    print(f"\n  Role: Associate   Query: {AGENT_QUERY}\n")

    results = {}

    for pred_name, policy_name, label_str, k, d in [
        ("Contributor  (k≥5)", "contributor", "contributor", 5, 1),
        ("Diversity    (d≥2)", "diversity",   "diversity",   1, 2),
    ]:
        print(sep())
        print(f"  Predicate: {pred_name}")
        print(sep())
        swap_policy(rewriter, policy_name)
        set_dim(conn, k=k, d=d)
        print_rewritten_sql(rewriter, AGENT_QUERY)
        print("\n  Results:")
        try:
            rows = sorted(rewriter.fetchall(AGENT_QUERY), key=lambda r: str(r[0]))
            rows = [r for r in rows if str(r[0]) != "__suppressed__"]
            print_results(rows)
            results[label_str] = rows
        except Exception as e:
            print(f"  ERROR: {e}")
            results[label_str] = []
        print()

    # Side-by-side
    print(sep("═"))
    print("  Side-by-Side — Same Role, Same Query, Two Predicates")
    print(sep("═"))
    col_w = 36
    print(f"  {'Contributor (k≥5 employees)':<{col_w}}  {'Diversity (d≥2 seniority levels)':<{col_w}}")
    print("  " + "─" * (col_w * 2 + 2))
    c_rows = results.get("contributor", [])
    d_rows = results.get("diversity", [])
    for i in range(max(len(c_rows), len(d_rows))):
        c_cell = f"{str(c_rows[i][0])[:20]:<20s}  ${float(c_rows[i][1]):>8,.0f}" if i < len(c_rows) else ""
        d_cell = f"{str(d_rows[i][0])[:20]:<20s}  ${float(d_rows[i][1]):>8,.0f}" if i < len(d_rows) else ""
        print(f"  {c_cell:<{col_w}}  {d_cell:<{col_w}}")
    print()
    print(f"  {f'{len(c_rows)} groups':<{col_w}}  {f'{len(d_rows)} groups':<{col_w}}")
    print()
    print("  Contributor merges departments with too few employees.")
    print("  Diversity merges departments with too little seniority variety.")
    print("  Same algorithm. Same hierarchy. Same query.")
    print("  SafeCoarsen doesn't know which predicate it's enforcing.")
    print()
    print(sep("═"))

    pause()

# ---------------------------------------------------------------------------
# Interactive Q&A
# ---------------------------------------------------------------------------

def interactive(conn, rewriter):
    print()
    print(sep("═"))
    print("  INTERACTIVE — Ask anything. Switch role or predicate live.")
    print(sep("═"))
    print()
    print("  Commands:")
    print("    !set role <vp|associate|intern>        switch role")
    print("    !set predicate <contributor|diversity> switch predicate")
    print("    !role / !predicate                     show current state")
    print("    !ledger                                show disclosure history")
    print("    !reset ledger                          clear disclosure history")
    print("    !debug                                 debug disclosure")
    print("    quit                                   exit")
    print()

    from safecoarsen.agent import Text2SQLSession
    session = Text2SQLSession(db_path=DB_PATH)
    session.set_role("associate")
    session.set_predicate("contributor")

    print(f"  Starting as: {session.role.upper()}  predicate: {session.predicate}")
    print()
    print(sep("═"))

    try:
        while True:
            sys.stdout.write("\nUser: ")
            sys.stdout.flush()
            try:
                user_input = sys.stdin.readline().strip()
            except (EOFError, KeyboardInterrupt):
                print("\n\nAI: Session ended.")
                break

            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "q"):
                print("AI: Goodbye.")
                break
            if user_input.lower() == "!role":
                print(f"AI: Current role: {session.role.upper()}  (k_threshold = {session.k})")
                continue
            if user_input.lower() == "!predicate":
                print(f"AI: Current predicate: {session.predicate}")
                continue
            if user_input.lower().startswith("!set role"):
                parts = user_input.split()
                if len(parts) < 3:
                    print("AI: Usage: !set role <vp|associate|intern>")
                    continue
                new_role = parts[2].lower()
                if session.set_role(new_role):
                    print(f"AI: Role updated → {session.role.upper()}  (k_threshold = {session.k})")
                else:
                    print(f"AI: Unknown role '{new_role}'. Choose from: {', '.join(ROLES)}")
                continue
            if user_input.lower().startswith("!set predicate"):
                parts = user_input.split()
                if len(parts) < 3:
                    print("AI: Usage: !set predicate <contributor|diversity>")
                    continue
                new_pred = parts[2].lower()
                if session.set_predicate(new_pred):
                    print(f"AI: Predicate updated → {session.predicate}")
                    if session.predicate == "contributor":
                        print(f"    Safety: at least k={session.k} contributors per group")
                    else:
                        print(f"    Safety: at least d distinct seniority levels per group")
                else:
                    print(f"AI: Unknown predicate '{new_pred}'. Choose from: {', '.join(PREDICATES)}")
                continue
            if user_input.lower() == "!ledger":
                state = session.ledger_state()
                if not state:
                    print("AI: Ledger is empty — no disclosures recorded yet.")
                else:
                    print("AI: Disclosure ledger (current session):")
                    for src, label in sorted(state.items()):
                        label_str = label if label is not None else "(suppressed)"
                        print(f"    {src:<22s} → {label_str}")
                continue
            if user_input.strip() == "!debug":
                rows = session.conn.execute("SELECT * FROM users").fetchall()
                print(f"users table: {rows}")
                seniority = session.conn.execute(
                    "SELECT department, LIST(DISTINCT seniority) FROM compensation GROUP BY department"
                ).fetchall()
                for dept, levels in seniority:
                    print(f"  {dept}: {sorted(levels)}")
            if user_input.lower() == "!reset ledger":
                session.reset_ledger()
                print("AI: Ledger cleared — fresh session.")
                continue
            if user_input.startswith("!"):
                print(f"AI: Unknown command. Type 'quit' to exit.")
                continue

            print(sep())
            session.ask(user_input)
            print(sep())

    finally:
        session.close()

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not os.path.exists(DB_PATH):
        print(f"Error: {DB_PATH} not found. Run 'python -m safecoarsen.datasets.setup_demo_db' first.")
        sys.exit(1)

    conn = duckdb.connect(DB_PATH)

    # Build rewriter and register both families
    rewriter = SQLRewriter(conn=conn)

    rewriter.register_sc_family(
        name="contributor_threshold",
        predicate=_make_predicate,
        merge=_make_merge,
        label=_label,
    )

    seniority_by_dept = {}
    for dept, levels in conn.execute("""
        SELECT department, LIST(DISTINCT seniority) FROM compensation GROUP BY department
    """).fetchall():
        seniority_by_dept[dept] = set(levels)
    div_pred, div_merge, div_label = _build_diversity_family(seniority_by_dept)
    rewriter.register_sc_family(
        name="subgroup_diversity",
        predicate=div_pred,
        merge=div_merge,
        label=div_label,
    )

    print()
    print(sep("═"))
    print("  SafeCoarsen — Unified Live Demo")
    print("  Detection + Repair + Generality")
    print(sep("═"))
    print()
    print("  This demo has three acts followed by live Q&A.")
    print("  Act 1: Contributor threshold — role-adaptive coarsening")
    print("  Act 2: Subgroup diversity   — seniority-aware coarsening")
    print("  Act 3: Side-by-side         — same query, two predicates")
    print("  Interactive: open Q&A with live switching")
    print()

    pause()

    act1(conn, rewriter)
    act2(conn, rewriter)
    act3(conn, rewriter)

    conn.close()

    # Interactive session opens its own connection
    interactive(None, None)

if __name__ == "__main__":
    main()