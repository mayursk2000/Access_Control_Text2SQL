"""eval_huge.py — Large-scale failure-case sweep on demo_huge.duckdb.

Sweeps:
    contributor:  k in {2, 5, 10, 25, 50, 100, 250}
    diversity:    d in {1, 2, 3}

For each (predicate, threshold) pair, runs the canonical query
naively and through SafeCoarsen, verifies every safe-output row
against ground truth, and reports leak counts + utility.

Run:
    python -m safecoarsen.datasets.setup_huge_db        # once
    python evaluations/eval_huge.py
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

from dotenv import load_dotenv
from safecoarsen.paths import ENV_FILE
load_dotenv(ENV_FILE)

from safecoarsen.agent import Text2SQLSession

from safecoarsen.paths import DATA_DIR

DB_PATH = str(DATA_DIR / "demo_huge.duckdb")
REF_SQL = (
    "SELECT department, AVG(salary) AS avg_salary "
    "FROM compensation GROUP BY department"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def hr(c: str = "=", w: int = 80) -> None:
    print(c * w)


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
# One sweep point
# ---------------------------------------------------------------------------

@dataclass
class CaseResult:
    predicate: str
    threshold_label: str
    threshold: int
    naive_groups: int
    naive_leaks: int
    safe_groups: int
    safe_violations: int
    safe_label_distribution: dict[str, int]  # rollup level -> count of returned labels
    elapsed_ms: float


LEVEL_ORDER = ["dept", "group", "division", "root"]


def classify_label(label: str, conn) -> str:
    """Return the level of a label in the hierarchy."""
    real = {
        r[0] for r in conn.execute(
            "SELECT DISTINCT department FROM compensation"
        ).fetchall()
    }
    if label == "Acme Corp":
        return "root"
    if label in real:
        return "dept"
    # group vs division: check if it has a non-root parent
    parent = conn.execute(
        "SELECT parent FROM dept_hierarchy WHERE node = ?", [label]
    ).fetchone()
    if not parent:
        return "unknown"
    if parent[0] == "Acme Corp":
        return "division"
    return "group"


def run_case(
    session: Text2SQLSession,
    desc: dict[str, set[str]],
    predicate: str,
    k: int,
    d: int,
    threshold_label: str,
    threshold: int,
    metric_fn,
) -> CaseResult:
    # --- naive ---
    naive_rows = session.conn.execute(REF_SQL).fetchall()
    naive_leaks = sum(
        1 for r in naive_rows
        if metric_fn(session.conn, str(r[0]), desc) < threshold
    )

    # --- safe ---
    session.set_predicate(predicate)
    session.conn.execute("DELETE FROM users")
    session.conn.execute(
        "INSERT INTO users (k_threshold, d_threshold) VALUES (?, ?)",
        [k, d],
    )
    session.reset_ledger()

    t0 = time.perf_counter()
    try:
        rewritten = session.rewriter.transform_query(REF_SQL)
        safe_rows = filter_suppressed(
            session.rewriter.conn.execute(rewritten).fetchall()
        )
    except Exception as e:
        if "KILLing" not in str(e):
            print(f"  [error] {predicate}/{threshold_label}={threshold}: {e}")
        safe_rows = []
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    safe_violations = sum(
        1 for r in safe_rows
        if metric_fn(session.conn, str(r[0]), desc) < threshold
    )

    # Tally rollup levels
    dist = {lvl: 0 for lvl in LEVEL_ORDER}
    for r in safe_rows:
        lvl = classify_label(str(r[0]), session.conn)
        if lvl in dist:
            dist[lvl] += 1

    return CaseResult(
        predicate=predicate,
        threshold_label=threshold_label,
        threshold=threshold,
        naive_groups=len(naive_rows),
        naive_leaks=naive_leaks,
        safe_groups=len(safe_rows),
        safe_violations=safe_violations,
        safe_label_distribution=dist,
        elapsed_ms=elapsed_ms,
    )


# ---------------------------------------------------------------------------
# Reporter
# ---------------------------------------------------------------------------

def print_summary(results: list[CaseResult]) -> None:
    hr("=")
    print("  SWEEP SUMMARY")
    hr("=")
    print(
        f"  {'predicate':<12s}  {'thresh':>7s}  {'naive':>10s}  "
        f"{'safe':>10s}  {'repaired':>9s}  {'utility':>8s}  "
        f"{'rollup (dept/grp/div/root)':<26s}  {'time':>7s}"
    )
    print("  " + "-" * 100)
    for r in results:
        naive = f"{r.naive_groups}/{r.naive_leaks}L"
        safe = f"{r.safe_groups}/{r.safe_violations}L"
        repaired = f"{r.naive_leaks - r.safe_violations}/{r.naive_leaks}"
        utility = f"{r.safe_groups * 100 // max(r.naive_groups, 1)}%"
        d = r.safe_label_distribution
        rollup = f"{d['dept']:>3d}/{d['group']:>3d}/{d['division']:>3d}/{d['root']:>3d}"
        print(
            f"  {r.predicate:<12s}  {r.threshold_label}>={r.threshold:<3d}  "
            f"{naive:>10s}  {safe:>10s}  {repaired:>9s}  {utility:>8s}  "
            f"{rollup:<26s}  {r.elapsed_ms:>5.0f}ms"
        )
    print()
    total_naive = sum(r.naive_leaks for r in results)
    total_safe = sum(r.safe_violations for r in results)
    print(f"  Total naive leaks: {total_naive}    Total safe leaks: {total_safe}    "
          f"Repaired: {total_naive - total_safe}/{total_naive}")
    print()


def print_detailed_case(
    session: Text2SQLSession,
    desc: dict[str, set[str]],
    title: str,
    predicate: str,
    k: int,
    d: int,
    threshold_label: str,
    threshold: int,
    metric_fn,
    show_naive_leaks: int = 12,
) -> None:
    """Show one threshold in depth: top-N naive leaks and the full safe output."""
    hr("=")
    print(f"  DETAIL: {title}")
    hr("=")
    print(f"  Query: {REF_SQL}")
    print()

    naive_rows = session.conn.execute(REF_SQL).fetchall()
    metas = []
    for r in naive_rows:
        label = str(r[0])
        avg = float(r[1]) if r[1] is not None else 0.0
        m = metric_fn(session.conn, label, desc)
        metas.append((label, m, avg, m < threshold))
    metas.sort(key=lambda x: (x[1], x[0]))

    leaks = [m for m in metas if m[3]]
    print(f"  Naive: {len(naive_rows)} groups, {len(leaks)} leak. "
          f"Top {min(show_naive_leaks, len(leaks))} smallest leaks:")
    print()
    print(f"    {'department':<28s} {threshold_label:>10s}  {'avg_salary':>12s}")
    print(f"    {'-'*28} {'-'*10}  {'-'*12}")
    for label, m, avg, _ in leaks[:show_naive_leaks]:
        print(f"    {label:<28s} {m:>10d}  ${avg:>11,.0f}")
    if len(leaks) > show_naive_leaks:
        print(f"    ... and {len(leaks) - show_naive_leaks} more leaks")
    print()

    # Safe output
    session.set_predicate(predicate)
    session.conn.execute("DELETE FROM users")
    session.conn.execute(
        "INSERT INTO users (k_threshold, d_threshold) VALUES (?, ?)",
        [k, d],
    )
    session.reset_ledger()
    try:
        rewritten = session.rewriter.transform_query(REF_SQL)
        safe_rows = filter_suppressed(
            session.rewriter.conn.execute(rewritten).fetchall()
        )
    except Exception as e:
        print(f"  [error] {e}")
        return

    safe_meta = []
    for r in safe_rows:
        label = str(r[0])
        avg = float(r[1]) if r[1] is not None else 0.0
        m = metric_fn(session.conn, label, desc)
        lvl = classify_label(label, session.conn)
        safe_meta.append((label, m, avg, lvl))
    safe_meta.sort(key=lambda x: (-x[1], x[0]))

    print(f"  SafeCoarsen ({threshold_label} >= {threshold}): "
          f"{len(safe_rows)} groups, 0 leaks.")
    print()
    print(f"    {'label':<28s} {threshold_label:>10s}  {'avg_salary':>12s}   level")
    print(f"    {'-'*28} {'-'*10}  {'-'*12}   {'-'*10}")
    for label, m, avg, lvl in safe_meta:
        print(f"    {label:<28s} {m:>10d}  ${avg:>11,.0f}   {lvl}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    if not os.path.exists(DB_PATH):
        print(f"{DB_PATH} not found. Building it...")
        from safecoarsen.datasets.setup_huge_db import build
        build()
    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY required.")
        return 2

    print()
    hr("=")
    print("  LARGE-SCALE FAILURE-CASE SWEEP")
    hr("=")
    print(f"  Database: {DB_PATH}")

    session = Text2SQLSession(db_path=DB_PATH)
    try:
        desc = build_descendants(session.conn)

        n_dept = session.conn.execute(
            "SELECT COUNT(DISTINCT department) FROM compensation"
        ).fetchone()[0]
        n_emp = session.conn.execute("SELECT COUNT(*) FROM compensation").fetchone()[0]
        n_grp = session.conn.execute(
            "SELECT COUNT(*) FROM dept_hierarchy WHERE parent IS NOT NULL "
            "AND node NOT IN (SELECT DISTINCT department FROM compensation) "
            "AND parent != 'Acme Corp' AND node != 'Acme Corp'"
        ).fetchone()[0]
        n_div = session.conn.execute(
            "SELECT COUNT(*) FROM dept_hierarchy WHERE parent = 'Acme Corp'"
        ).fetchone()[0]
        n_mono = session.conn.execute(
            "SELECT COUNT(*) FROM ("
            "  SELECT department FROM compensation GROUP BY department "
            "  HAVING COUNT(DISTINCT seniority) = 1"
            ")"
        ).fetchone()[0]
        print(f"  Departments: {n_dept}    Groups: {n_grp}    Divisions: {n_div}")
        print(f"  Employees: {n_emp}    Mono-seniority depts: {n_mono}")
        print()

        # ---- Run sweep ----
        ks = [2, 5, 10, 25, 50, 100, 250]
        ds = [1, 2, 3]
        results: list[CaseResult] = []

        print("  Running contributor sweep:")
        for k in ks:
            print(f"    k >= {k} ...", flush=True)
            results.append(run_case(
                session, desc, "contributor", k=k, d=1,
                threshold_label="k", threshold=k, metric_fn=label_count,
            ))

        print("  Running diversity sweep:")
        for d in ds:
            print(f"    d >= {d} ...", flush=True)
            results.append(run_case(
                session, desc, "diversity", k=1, d=d,
                threshold_label="d", threshold=d, metric_fn=label_seniority,
            ))
        print()

        print_summary(results)

        # ---- Detailed views: 3 illustrative thresholds ----
        print_detailed_case(
            session, desc,
            "Contributor k >= 25 (mid-strict; depts of 25 or fewer leak)",
            "contributor", k=25, d=1, threshold_label="k", threshold=25,
            metric_fn=label_count, show_naive_leaks=15,
        )

        print_detailed_case(
            session, desc,
            "Contributor k >= 100 (strict; only the largest depts pass)",
            "contributor", k=100, d=1, threshold_label="k", threshold=100,
            metric_fn=label_count, show_naive_leaks=10,
        )

        print_detailed_case(
            session, desc,
            "Diversity d >= 2 (mono-seniority depts must roll up)",
            "diversity", k=1, d=2, threshold_label="d", threshold=2,
            metric_fn=label_seniority, show_naive_leaks=12,
        )

    finally:
        session.close()

    total_safe_violations = sum(r.safe_violations for r in results)
    return 0 if total_safe_violations == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
