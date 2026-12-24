"""eval_failure_cases.py — Naive SQL vs SafeCoarsen, side-by-side.

For each scenario (k>=5, k>=10, d>=2, d>=3) this prints:
    - the raw SQL output (no privacy layer) with each row marked LEAK / ok
    - the SafeCoarsen output with each row's verified group size / seniority count
    - a verdict line summarising leaks fixed and utility preserved

The goal is to show, on a deliberately-edge-case database, what the system
actually catches and how it repairs it.

Run:
    python -m safecoarsen.datasets.setup_complex_db        # once
    python evaluations/eval_failure_cases.py
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

from dotenv import load_dotenv
from safecoarsen.paths import ENV_FILE
load_dotenv(ENV_FILE)

from safecoarsen.agent import Text2SQLSession

from safecoarsen.paths import DATA_DIR

DB_PATH = str(DATA_DIR / "demo_complex.duckdb")
REF_SQL = (
    "SELECT department, AVG(salary) AS avg_salary "
    "FROM compensation GROUP BY department"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def hr(char: str = "=", w: int = 78) -> None:
    print(char * w)


def build_descendants(conn) -> dict[str, set[str]]:
    real = {
        r[0] for r in conn.execute(
            "SELECT DISTINCT department FROM compensation"
        ).fetchall()
    }
    children: dict[str, list[str]] = {}
    nodes: set[str] = set()
    for n, p in conn.execute("SELECT node, parent FROM dept_hierarchy").fetchall():
        nodes.add(n)
        if p:
            children.setdefault(p, []).append(n)
            nodes.add(p)
    desc: dict[str, set[str]] = {}

    def walk(x: str) -> set[str]:
        if x in desc:
            return desc[x]
        s: set[str] = set()
        if x in real:
            s.add(x)
        for c in children.get(x, []):
            s |= walk(c)
        desc[x] = s
        return s

    for n in nodes:
        walk(n)
    return desc


def label_count(conn, label: str, desc: dict[str, set[str]]) -> int:
    leaves = desc.get(label) or {label}
    if not leaves:
        return 0
    placeholders = ",".join("?" * len(leaves))
    return conn.execute(
        f"SELECT COUNT(DISTINCT employee_id) FROM compensation "
        f"WHERE department IN ({placeholders})",
        list(leaves),
    ).fetchone()[0]


def label_seniority(conn, label: str, desc: dict[str, set[str]]) -> int:
    leaves = desc.get(label) or {label}
    if not leaves:
        return 0
    placeholders = ",".join("?" * len(leaves))
    return conn.execute(
        f"SELECT COUNT(DISTINCT seniority) FROM compensation "
        f"WHERE department IN ({placeholders})",
        list(leaves),
    ).fetchone()[0]


def filter_suppressed(rows: list[tuple]) -> list[tuple]:
    return [r for r in rows if not any(str(v) == "__suppressed__" for v in r)]


# ---------------------------------------------------------------------------
# Case runner
# ---------------------------------------------------------------------------

@dataclass
class Case:
    title: str
    predicate: str          # "contributor" or "diversity"
    k: int
    d: int
    metric_label: str       # "count" or "seniority"
    threshold: int
    metric_fn: object       # label_count or label_seniority


def run_case(session: Text2SQLSession, desc: dict[str, set[str]], case: Case) -> dict:
    hr("=")
    print(f"  {case.title}")
    hr("=")
    print(f"  Predicate : {case.predicate}")
    print(f"  Threshold : {case.metric_label} >= {case.threshold}")
    print(f"  Query     : {REF_SQL}")
    print()

    # ---- Naive: raw SQL on the underlying connection ----
    naive_rows = session.conn.execute(REF_SQL).fetchall()
    naive_meta = []
    leaks = 0
    for r in naive_rows:
        label = str(r[0])
        avg = float(r[1]) if r[1] is not None else 0.0
        m = case.metric_fn(session.conn, label, desc)
        is_leak = m < case.threshold
        if is_leak:
            leaks += 1
        naive_meta.append((label, m, avg, is_leak))
    naive_meta.sort(key=lambda x: (x[1], x[0]))  # smallest groups first

    print("  --- NAIVE OUTPUT (raw SQL, no privacy layer) ---")
    print(f"  {'department':<22s} {case.metric_label:>10s}  {'avg_salary':>12s}   verdict")
    print(f"  {'-'*22} {'-'*10}  {'-'*12}   {'-'*30}")
    for label, m, avg, is_leak in naive_meta:
        verdict = (
            f"[X] LEAK ({case.metric_label}={m} < {case.threshold})"
            if is_leak else "[+] ok"
        )
        print(f"  {label:<22s} {m:>10d}  ${avg:>11,.0f}   {verdict}")
    naive_total = len(naive_rows)
    leak_pct = (leaks * 100) // max(naive_total, 1)
    print(f"\n  -> {naive_total} groups, {leaks} leaks ({leak_pct}% of rows expose individuals)")
    print()

    # ---- SafeCoarsen: same query through the rewriter ----
    session.set_predicate(case.predicate)
    session.conn.execute("DELETE FROM users")
    session.conn.execute(
        "INSERT INTO users (k_threshold, d_threshold) VALUES (?, ?)",
        [case.k, case.d],
    )
    session.reset_ledger()

    safe_err = None
    try:
        rewritten = session.rewriter.transform_query(REF_SQL)
        safe_rows = filter_suppressed(
            session.rewriter.conn.execute(rewritten).fetchall()
        )
    except Exception as e:
        safe_err = str(e)
        safe_rows = []

    safe_meta = []
    safe_violations = 0
    for r in safe_rows:
        label = str(r[0])
        avg = float(r[1]) if r[1] is not None else 0.0
        m = case.metric_fn(session.conn, label, desc)
        if m < case.threshold:
            safe_violations += 1
        safe_meta.append((label, m, avg))
    safe_meta.sort(key=lambda x: (-x[1], x[0]))  # largest groups first

    print(f"  --- SAFECOARSEN OUTPUT ({case.metric_label} >= {case.threshold}, COARSEN repair) ---")
    if safe_err and "KILLing" in safe_err:
        print("  (no safe repair at this threshold -- all groups suppressed)")
    elif safe_err:
        print(f"  ERROR: {safe_err}")
    elif not safe_rows:
        print("  (no rows returned)")
    else:
        print(f"  {'label':<22s} {case.metric_label:>10s}  {'avg_salary':>12s}   verdict")
        print(f"  {'-'*22} {'-'*10}  {'-'*12}   {'-'*30}")
        for label, m, avg in safe_meta:
            verdict = (
                "[+] safe" if m >= case.threshold
                else f"[X] STILL LEAKS ({case.metric_label}={m})"
            )
            print(f"  {label:<22s} {m:>10d}  ${avg:>11,.0f}   {verdict}")
    print(f"\n  -> {len(safe_rows)} groups, {safe_violations} violations")
    print()

    # ---- Verdict ----
    print("  --- VERDICT ---")
    print(f"  Leaks before SafeCoarsen : {leaks}")
    print(f"  Leaks after  SafeCoarsen : {safe_violations}")
    fixed = leaks - safe_violations
    print(f"  Repaired                 : {fixed} of {leaks}")
    if naive_total:
        retained_pct = (len(safe_rows) * 100) // naive_total
        print(f"  Utility (groups kept)    : {len(safe_rows)}/{naive_total} "
              f"({retained_pct}% of naive granularity)")
    print()

    return {
        "case": case.title,
        "naive_rows": naive_total,
        "naive_leaks": leaks,
        "safe_rows": len(safe_rows),
        "safe_leaks": safe_violations,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    if not os.path.exists(DB_PATH):
        print(f"{DB_PATH} not found. Building it now...")
        from safecoarsen.datasets.setup_complex_db import build
        build()
    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY required (Text2SQLSession ctor instantiates ChatOpenAI).")
        return 2

    print()
    hr("=")
    print("  FAILURE-CASE EVAL  -  Naive SQL vs SafeCoarsen, side-by-side")
    hr("=")
    print()
    print(f"  Database: {DB_PATH}")

    session = Text2SQLSession(db_path=DB_PATH)
    try:
        desc = build_descendants(session.conn)
        sizes = session.conn.execute(
            "SELECT department, COUNT(*) FROM compensation GROUP BY department ORDER BY 2"
        ).fetchall()
        print(f"  Departments: {len(sizes)}  (sizes: {[s[1] for s in sizes]})")
        mono = [
            d for d, levs in session.conn.execute(
                "SELECT department, LIST(DISTINCT seniority) FROM compensation "
                "GROUP BY department"
            ).fetchall() if len(levs) == 1
        ]
        print(f"  Mono-seniority depts: {len(mono)}")
        print()

        cases = [
            Case(
                "CASE 1: Contributor (k >= 5)  -  small teams expose individuals",
                "contributor", k=5, d=1,
                metric_label="count", threshold=5, metric_fn=label_count,
            ),
            Case(
                "CASE 2: Contributor (k >= 10) -  stricter; mid teams also leak",
                "contributor", k=10, d=1,
                metric_label="count", threshold=10, metric_fn=label_count,
            ),
            Case(
                "CASE 3: Diversity (d >= 2)    -  mono-seniority teams expose level",
                "diversity", k=1, d=2,
                metric_label="seniority", threshold=2, metric_fn=label_seniority,
            ),
            Case(
                "CASE 4: Diversity (d >= 3)    -  strictest; full mix required",
                "diversity", k=1, d=3,
                metric_label="seniority", threshold=3, metric_fn=label_seniority,
            ),
        ]

        summary = [run_case(session, desc, c) for c in cases]
    finally:
        session.close()

    # ---- Final summary table ----
    hr("=")
    print("  FINAL SUMMARY")
    hr("=")
    print(f"  {'case':<55s}  {'naive':>10s}  {'safe':>10s}")
    print(f"  {'-'*55}  {'-'*10}  {'-'*10}")
    for s in summary:
        title = s["case"][:55]
        naive = f"{s['naive_rows']}r/{s['naive_leaks']}L"
        safe  = f"{s['safe_rows']}r/{s['safe_leaks']}L"
        print(f"  {title:<55s}  {naive:>10s}  {safe:>10s}")
    print()
    print("  Legend: <rows>r / <leaks>L     (a leak is a group whose underlying")
    print("  subtree fails the predicate threshold and would expose individuals).")
    print()
    total_naive_leaks = sum(s["naive_leaks"] for s in summary)
    total_safe_leaks = sum(s["safe_leaks"] for s in summary)
    print(f"  Across all cases: {total_naive_leaks} naive leaks  ->  "
          f"{total_safe_leaks} after SafeCoarsen")
    print()
    return 0 if total_safe_leaks == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
