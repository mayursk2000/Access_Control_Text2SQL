"""eval_harness.py — Evaluation harness for the Text2SQL + SafeCoarsen agent.

What it tests
-------------
1. SQL generation         — LLM emits SQL for analytical questions, NOT_ANALYTICAL otherwise.
2. NOT_ANALYTICAL routing — graph short-circuits (no rewriter call, no results).
3. Privacy (contributor)  — every returned group's department subtree contains >= k employees.
4. Privacy (diversity)    — every returned group's subtree contains >= d distinct seniority levels.
5. Role monotonicity      — VP groups >= Associate groups >= Intern groups.
6. Predicate diff         — same role + same SQL under contributor vs diversity gives different labels.
7. End-to-end smoke       — full LLM -> rewriter -> safe results pipeline.

Run:
    python -m safecoarsen.datasets.setup_demo_db        # once
    python evaluations/eval_harness.py
"""

from __future__ import annotations

import io
import os
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass, field

from dotenv import load_dotenv
from safecoarsen.paths import ENV_FILE
load_dotenv(ENV_FILE)

from safecoarsen.agent import Text2SQLSession, AgentState

from safecoarsen.paths import DATA_DIR

DB_PATH = str(DATA_DIR / "demo.duckdb")

# Reference SQL used by the privacy / monotonicity / differentiation tests.
# Picking one canonical query so privacy ground-truth checks are tractable
# (no WHERE filters means leaves of a label fully define the underlying rows).
REF_SQL_AVG = "SELECT department, AVG(salary) AS avg_salary FROM compensation GROUP BY department"

# ---------------------------------------------------------------------------
# Hierarchy helpers — map any label (real or rolled-up) to its leaf departments
# ---------------------------------------------------------------------------

def build_descendant_leaves(conn) -> dict[str, set[str]]:
    real_depts = {
        row[0] for row in conn.execute(
            "SELECT DISTINCT department FROM compensation"
        ).fetchall()
    }
    children: dict[str, list[str]] = {}
    all_nodes: set[str] = set()
    for node, parent in conn.execute(
        "SELECT node, parent FROM dept_hierarchy"
    ).fetchall():
        all_nodes.add(node)
        if parent is not None:
            children.setdefault(parent, []).append(node)
            all_nodes.add(parent)

    descendants: dict[str, set[str]] = {}

    def walk(node: str) -> set[str]:
        if node in descendants:
            return descendants[node]
        s: set[str] = set()
        if node in real_depts:
            s.add(node)
        for c in children.get(node, []):
            s |= walk(c)
        descendants[node] = s
        return s

    for n in all_nodes:
        walk(n)
    return descendants


def count_employees(conn, leaves: set[str]) -> int:
    if not leaves:
        return 0
    placeholders = ",".join("?" * len(leaves))
    return conn.execute(
        f"SELECT COUNT(DISTINCT employee_id) FROM compensation "
        f"WHERE department IN ({placeholders})",
        list(leaves),
    ).fetchone()[0]


def count_seniority(conn, leaves: set[str]) -> int:
    if not leaves:
        return 0
    placeholders = ",".join("?" * len(leaves))
    return conn.execute(
        f"SELECT COUNT(DISTINCT seniority) FROM compensation "
        f"WHERE department IN ({placeholders})",
        list(leaves),
    ).fetchone()[0]


# ---------------------------------------------------------------------------
# Result framework
# ---------------------------------------------------------------------------

@dataclass
class TestResult:
    name: str
    category: str
    passed: bool
    details: str = ""


RESULTS: list[TestResult] = []


def record(name: str, category: str, passed: bool, details: str = "") -> None:
    RESULTS.append(TestResult(name, category, passed, details))


# ---------------------------------------------------------------------------
# Agent invocation helpers
# ---------------------------------------------------------------------------

def run_question(session: Text2SQLSession, question: str) -> AgentState:
    """Drive the full LangGraph pipeline. Suppresses agent stdout."""
    state: AgentState = {
        "question": question,
        "sql": "",
        "rewritten_sql": "",
        "results": [],
        "error": None,
        "role": session.role,
        "k": session.k,
    }
    with redirect_stdout(io.StringIO()):
        return session.graph.invoke(state)


def run_with_sql(session: Text2SQLSession, sql: str) -> dict:
    """Bypass the LLM and exercise rewriter + execution only."""
    try:
        rewritten = session.rewriter.transform_query(sql)
        rows = session.rewriter.conn.execute(rewritten).fetchall()
        return {"sql": sql, "rewritten_sql": rewritten, "results": rows, "error": None}
    except Exception as e:
        return {"sql": sql, "rewritten_sql": "", "results": [], "error": str(e)}


def filter_suppressed(rows: list[tuple]) -> list[tuple]:
    return [r for r in rows if not any(str(v) == "__suppressed__" for v in r)]


def set_thresholds(session: Text2SQLSession, k: int, d: int) -> None:
    session.conn.execute("DELETE FROM users")
    session.conn.execute(
        "INSERT INTO users (k_threshold, d_threshold) VALUES (?, ?)",
        [k, d],
    )


# ---------------------------------------------------------------------------
# Suites
# ---------------------------------------------------------------------------

def test_sql_generation(session: Text2SQLSession) -> None:
    cases = [
        ("What is the average salary by department?",          True),
        ("How many employees are in each department?",         True),
        ("Which departments earn more than 140k on average?",  True),
        ("hello there",                                        False),
        ("What time is it?",                                   False),
    ]
    for q, expect_sql in cases:
        s = run_question(session, q)
        got_sql = bool(s.get("sql")) and s.get("error") != "NOT_ANALYTICAL"
        passed = got_sql == expect_sql
        details = f"expected_sql={expect_sql} got_sql={got_sql} sql={s.get('sql','')[:80]!r}"
        record(f"sql_gen: {q[:40]!r}", "sql_generation", passed, details)


def test_not_analytical_routing(session: Text2SQLSession) -> None:
    s = run_question(session, "hi, how's it going?")
    ok = (
        s.get("error") == "NOT_ANALYTICAL"
        and not s.get("rewritten_sql")
        and not s.get("results")
    )
    record(
        "not_analytical short-circuits before rewriter",
        "routing",
        ok,
        f"error={s.get('error')!r} rewritten={bool(s.get('rewritten_sql'))} "
        f"results={len(s.get('results') or [])}",
    )


def test_privacy_contributor(
    session: Text2SQLSession,
    descendants: dict[str, set[str]],
) -> None:
    session.set_predicate("contributor")
    for role in ("vp", "associate", "intern"):
        session.set_role(role)
        k = session.k
        out = run_with_sql(session, REF_SQL_AVG)
        if out["error"] and "KILLing" not in out["error"]:
            record(
                f"contributor k={k} ({role}) executes cleanly",
                "privacy",
                False,
                out["error"],
            )
            continue
        rows = filter_suppressed(out["results"])
        violations = []
        for row in rows:
            label = str(row[0])
            leaves = descendants.get(label) or {label}
            cnt = count_employees(session.conn, leaves)
            if cnt < k:
                violations.append(f"{label}: count={cnt} < k={k}")
        record(
            f"contributor k={k} ({role}) every group >= k",
            "privacy",
            not violations,
            "; ".join(violations) if violations else f"{len(rows)} groups OK",
        )


def test_privacy_diversity(
    session: Text2SQLSession,
    descendants: dict[str, set[str]],
) -> None:
    session.set_predicate("diversity")
    for d in (1, 2, 3):
        set_thresholds(session, k=1, d=d)
        session.reset_ledger()
        out = run_with_sql(session, REF_SQL_AVG)
        if out["error"] and "KILLing" not in out["error"]:
            record(f"diversity d={d} executes cleanly", "privacy", False, out["error"])
            continue
        rows = filter_suppressed(out["results"])
        violations = []
        for row in rows:
            label = str(row[0])
            leaves = descendants.get(label) or {label}
            ds = count_seniority(session.conn, leaves)
            if ds < d:
                violations.append(f"{label}: seniority={ds} < d={d}")
        record(
            f"diversity d={d} every group >= d seniority levels",
            "privacy",
            not violations,
            "; ".join(violations) if violations else f"{len(rows)} groups OK",
        )


def test_role_monotonicity(session: Text2SQLSession) -> None:
    session.set_predicate("contributor")
    counts: dict[str, int] = {}
    labels: dict[str, set[str]] = {}
    for role in ("vp", "associate", "intern"):
        session.set_role(role)  # this also resets the ledger
        out = run_with_sql(session, REF_SQL_AVG)
        rows = filter_suppressed(out["results"])
        counts[role] = len(rows)
        labels[role] = {str(r[0]) for r in rows}

    ordered = counts["vp"] >= counts["associate"] >= counts["intern"]
    record(
        "role monotonicity: |vp| >= |associate| >= |intern|",
        "monotonicity",
        ordered,
        f"vp={counts['vp']} assoc={counts['associate']} intern={counts['intern']}",
    )

    # Sanity sub-check: VP and Intern should not produce identical label sets in this dataset
    record(
        "role monotonicity: vp and intern outputs differ",
        "monotonicity",
        labels["vp"] != labels["intern"],
        f"vp={sorted(labels['vp'])} intern={sorted(labels['intern'])}",
    )


def test_predicate_differentiation(session: Text2SQLSession) -> None:
    session.set_role("associate")  # k=5

    session.set_predicate("contributor")
    out_c = run_with_sql(session, REF_SQL_AVG)
    labels_c = {str(r[0]) for r in filter_suppressed(out_c["results"])}

    session.set_predicate("diversity")
    set_thresholds(session, k=1, d=2)
    session.reset_ledger()
    out_d = run_with_sql(session, REF_SQL_AVG)
    labels_d = {str(r[0]) for r in filter_suppressed(out_d["results"])}

    record(
        "predicate differentiation (associate, k>=5 vs d>=2)",
        "differentiation",
        labels_c != labels_d,
        f"contributor={sorted(labels_c)} diversity={sorted(labels_d)}",
    )


def test_end_to_end_smoke(session: Text2SQLSession) -> None:
    session.set_role("associate")
    session.set_predicate("contributor")
    s = run_question(session, "What is the average salary in each department?")
    rows = filter_suppressed(s.get("results") or [])
    ok = (
        s.get("error") in (None, "")
        and bool(s.get("sql"))
        and bool(s.get("rewritten_sql"))
        and len(rows) > 0
    )
    record(
        "end-to-end: question -> SQL -> rewritten -> rows",
        "smoke",
        ok,
        f"sql={bool(s.get('sql'))} rewritten={bool(s.get('rewritten_sql'))} "
        f"rows={len(rows)} error={s.get('error')!r}",
    )


# ---------------------------------------------------------------------------
# Reporter
# ---------------------------------------------------------------------------

def print_report() -> int:
    print()
    print("=" * 72)
    print("  EVALUATION REPORT")
    print("=" * 72)
    by_cat: dict[str, list[TestResult]] = {}
    for r in RESULTS:
        by_cat.setdefault(r.category, []).append(r)

    for cat, rs in by_cat.items():
        n_pass = sum(1 for r in rs if r.passed)
        status = "PASS" if n_pass == len(rs) else "FAIL"
        print(f"\n  [{status}] {cat:<18s}  {n_pass}/{len(rs)}")
        for r in rs:
            mark = " +  " if r.passed else " -  "
            print(f"   {mark}{r.name}")
            if r.details and (not r.passed):
                print(f"        -> {r.details}")
            elif r.details:
                print(f"        ({r.details})")

    total = len(RESULTS)
    total_pass = sum(1 for r in RESULTS if r.passed)
    print()
    print("-" * 72)
    print(f"  Overall: {total_pass}/{total} passed")
    print("=" * 72)
    return 0 if total_pass == total else 1


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    if not os.path.exists(DB_PATH):
        print(f"Error: {DB_PATH} not found. Run 'python -m safecoarsen.datasets.setup_demo_db' first.")
        return 2
    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY is not set.")
        return 2

    print("Booting Text2SQLSession...")
    session = Text2SQLSession(db_path=DB_PATH)
    descendants = build_descendant_leaves(session.conn)
    print(f"  hierarchy: {len(descendants)} nodes mapped to leaves")

    try:
        print("Running suites:")
        for label, fn in [
            ("sql_generation",        lambda: test_sql_generation(session)),
            ("not_analytical",        lambda: test_not_analytical_routing(session)),
            ("privacy/contributor",   lambda: test_privacy_contributor(session, descendants)),
            ("privacy/diversity",     lambda: test_privacy_diversity(session, descendants)),
            ("role_monotonicity",     lambda: test_role_monotonicity(session)),
            ("predicate_diff",        lambda: test_predicate_differentiation(session)),
            ("end_to_end_smoke",      lambda: test_end_to_end_smoke(session)),
        ]:
            print(f"  - {label} ...", flush=True)
            fn()
    finally:
        session.close()

    return print_report()


if __name__ == "__main__":
    sys.exit(main())
