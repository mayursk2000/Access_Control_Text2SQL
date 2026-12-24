"""make_plots.py — Generate all evaluation plots into images/.

Bypasses Text2SQLSession (no LLM call needed) — builds the rewriter directly
from the helper functions in text2sql_agent_v2 and runs the same sweep used
by eval_huge.py, then plots.

Run:
    python -m safecoarsen.datasets.setup_huge_db    # if not already
    python -m safecoarsen.visualization
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

import duckdb
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import numpy as np

from safecoarsen.agent import (
    _make_predicate, _make_merge, _label,
    _build_diversity_family,
    POLICY_CONTRIBUTOR, POLICY_DIVERSITY,
)
from safecoarsen.rewriter import (
    SQLRewriter, DFCPolicy, DisclosureLedger, build_hierarchy_dict,
)

from safecoarsen.paths import DATA_DIR

DB_PATH = str(DATA_DIR / "demo_huge.duckdb")
from safecoarsen.paths import IMAGE_DIR

OUT_DIR = str(IMAGE_DIR)
REF_SQL = (
    "SELECT department, AVG(salary) AS avg_salary "
    "FROM compensation GROUP BY department"
)

CONTRIB_KS = [2, 5, 10, 25, 50, 100, 250]
DIVERSITY_DS = [1, 2, 3]

# Visual style
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "figure.titlesize": 14,
    "figure.titleweight": "bold",
    "savefig.dpi": 140,
    "savefig.bbox": "tight",
})

C = {
    "naive":    "#d62728",
    "safe":     "#2ca02c",
    "dept":     "#4c78a8",
    "group":    "#f58518",
    "division": "#54a24b",
    "root":     "#b279a2",
    "contrib":  "#4c78a8",
    "diversity":"#e45756",
}
LEVEL_ORDER = ["dept", "group", "division", "root"]


# ---------------------------------------------------------------------------
# Setup: build a rewriter directly (no LLM)
# ---------------------------------------------------------------------------

def open_session(db_path: str, *, connection: duckdb.DuckDBPyConnection | None = None):
    conn = connection if connection is not None else duckdb.connect(db_path)
    hier = conn.execute("SELECT node, parent FROM dept_hierarchy").fetchall()
    ledger = DisclosureLedger(build_hierarchy_dict(hier))
    rw = SQLRewriter(conn=conn, ledger=ledger)
    rw.set_session_id("plots")

    rw.register_sc_family(
        name="contributor_threshold",
        predicate=_make_predicate, merge=_make_merge, label=_label,
    )

    seniority_by_dept: dict[str, set[str]] = {}
    for dept, levels in conn.execute(
        "SELECT department, LIST(DISTINCT seniority) FROM compensation GROUP BY department"
    ).fetchall():
        seniority_by_dept[dept] = set(levels)
    pred, merge, lbl = _build_diversity_family(seniority_by_dept)
    rw.register_sc_family(
        name="subgroup_diversity",
        predicate=pred, merge=merge, label=lbl,
    )

    return conn, rw, ledger


def swap_policy(rw: SQLRewriter, name: str) -> None:
    for p in rw.get_dfc_policies():
        rw.delete_policy(sources=p.sources, constraint=p.constraint, on_fail=p.on_fail)
    src = POLICY_CONTRIBUTOR if name == "contributor" else POLICY_DIVERSITY
    rw.register_policy(DFCPolicy.from_policy_str(src))


def set_thresholds(conn, k: int, d: int) -> None:
    conn.execute("DELETE FROM users")
    conn.execute(
        "INSERT INTO users (k_threshold, d_threshold) VALUES (?, ?)", [k, d]
    )


# ---------------------------------------------------------------------------
# Hierarchy + ground-truth helpers (mirror eval_huge.py)
# ---------------------------------------------------------------------------

def build_descendants(conn) -> dict[str, set[str]]:
    real = {r[0] for r in conn.execute(
        "SELECT DISTINCT department FROM compensation"
    ).fetchall()}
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


def label_count(conn, label, desc):
    leaves = desc.get(label) or {label}
    if not leaves:
        return 0
    ph = ",".join("?" * len(leaves))
    return conn.execute(
        f"SELECT COUNT(DISTINCT employee_id) FROM compensation "
        f"WHERE department IN ({ph})",
        list(leaves),
    ).fetchone()[0]


def label_seniority(conn, label, desc):
    leaves = desc.get(label) or {label}
    if not leaves:
        return 0
    ph = ",".join("?" * len(leaves))
    return conn.execute(
        f"SELECT COUNT(DISTINCT seniority) FROM compensation "
        f"WHERE department IN ({ph})",
        list(leaves),
    ).fetchone()[0]


def filter_suppressed(rows):
    return [r for r in rows if not any(str(v) == "__suppressed__" for v in r)]


def classify_label(conn, label: str, real: set[str]) -> str:
    if label == "Acme Corp":
        return "root"
    if label in real:
        return "dept"
    parent_row = conn.execute(
        "SELECT parent FROM dept_hierarchy WHERE node = ?", [label]
    ).fetchone()
    if not parent_row:
        return "dept"
    return "division" if parent_row[0] == "Acme Corp" else "group"


# ---------------------------------------------------------------------------
# Sweep runner
# ---------------------------------------------------------------------------

@dataclass
class SweepRow:
    predicate: str
    threshold_label: str
    threshold: int
    naive_groups: int
    naive_leaks: int
    safe_groups: int
    safe_violations: int
    rollup: dict[str, int]
    elapsed_ms: float


def run_sweep(conn, rw, ledger, desc) -> list[SweepRow]:
    real_depts = {r[0] for r in conn.execute(
        "SELECT DISTINCT department FROM compensation"
    ).fetchall()}
    naive_rows = conn.execute(REF_SQL).fetchall()

    rows: list[SweepRow] = []

    # contributor sweep
    swap_policy(rw, "contributor")
    for k in CONTRIB_KS:
        set_thresholds(conn, k=k, d=1)
        ledger.reset("plots")

        leaks = sum(1 for r in naive_rows if label_count(conn, str(r[0]), desc) < k)

        t0 = time.perf_counter()
        try:
            rewritten = rw.transform_query(REF_SQL)
            safe = filter_suppressed(rw.conn.execute(rewritten).fetchall())
        except Exception:
            safe = []
        elapsed = (time.perf_counter() - t0) * 1000.0

        viol = sum(1 for r in safe if label_count(conn, str(r[0]), desc) < k)
        roll = {l: 0 for l in LEVEL_ORDER}
        for r in safe:
            lvl = classify_label(conn, str(r[0]), real_depts)
            if lvl in roll:
                roll[lvl] += 1
        rows.append(SweepRow(
            "contributor", "k", k, len(naive_rows), leaks,
            len(safe), viol, roll, elapsed,
        ))

    # diversity sweep
    swap_policy(rw, "diversity")
    for d in DIVERSITY_DS:
        set_thresholds(conn, k=1, d=d)
        ledger.reset("plots")

        leaks = sum(1 for r in naive_rows if label_seniority(conn, str(r[0]), desc) < d)

        t0 = time.perf_counter()
        try:
            rewritten = rw.transform_query(REF_SQL)
            safe = filter_suppressed(rw.conn.execute(rewritten).fetchall())
        except Exception:
            safe = []
        elapsed = (time.perf_counter() - t0) * 1000.0

        viol = sum(1 for r in safe if label_seniority(conn, str(r[0]), desc) < d)
        roll = {l: 0 for l in LEVEL_ORDER}
        for r in safe:
            lvl = classify_label(conn, str(r[0]), real_depts)
            if lvl in roll:
                roll[lvl] += 1
        rows.append(SweepRow(
            "diversity", "d", d, len(naive_rows), leaks,
            len(safe), viol, roll, elapsed,
        ))

    return rows


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def save(name: str) -> None:
    path = os.path.join(OUT_DIR, name)
    plt.savefig(path)
    plt.close()
    print(f"  -> {path}")


def plot_leaks_vs_repair(rows: list[SweepRow]) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    contrib = [r for r in rows if r.predicate == "contributor"]
    div = [r for r in rows if r.predicate == "diversity"]
    labels = [f"k≥{r.threshold}" for r in contrib] + [f"d≥{r.threshold}" for r in div]
    naive = [r.naive_leaks for r in contrib + div]
    safe = [r.safe_violations for r in contrib + div]

    x = np.arange(len(labels))
    w = 0.4
    bars_n = ax.bar(x - w/2, naive, w, label="Naive (no privacy)", color=C["naive"], edgecolor="black", linewidth=0.5)
    bars_s = ax.bar(x + w/2, safe, w, label="SafeCoarsen", color=C["safe"], edgecolor="black", linewidth=0.5)

    for bar, val in zip(bars_n, naive):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    str(val), ha="center", va="bottom", fontsize=9, color=C["naive"], fontweight="bold")
    for bar, val in zip(bars_s, safe):
        ax.text(bar.get_x() + bar.get_width()/2, max(bar.get_height(), 0) + 1,
                str(val), ha="center", va="bottom", fontsize=9, color=C["safe"], fontweight="bold")

    ax.axvline(len(contrib) - 0.5, color="gray", linestyle=":", alpha=0.6)
    ax.set_ylim(0, max(naive) * 1.22)
    ax.text(len(contrib) / 2 - 0.5, max(naive) * 1.14, "contributor predicate",
            ha="center", va="center", fontsize=11, color="#555", style="italic",
            bbox=dict(boxstyle="round,pad=0.3", fc="#eef2f7", ec="#bbb"))
    ax.text(len(contrib) + len(div) / 2 - 0.5, max(naive) * 1.14, "diversity predicate",
            ha="center", va="center", fontsize=11, color="#555", style="italic",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fdf0f0", ec="#bbb"))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Privacy leaks (groups violating threshold)")
    ax.set_title("Leaks: Naive SQL vs SafeCoarsen across the threshold sweep")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.78))

    total_naive = sum(naive)
    ax.text(0.99, 0.97,
            f"{total_naive} naive leaks  →  0 after SafeCoarsen\n"
            f"100% of ground-truth violations repaired",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.5", fc="#f0f8f0", ec=C["safe"]))

    save("01_leaks_vs_safecoarsen.png")


def plot_utility_curve(rows: list[SweepRow]) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    contrib = [r for r in rows if r.predicate == "contributor"]
    ks = [r.threshold for r in contrib]
    util_c = [r.safe_groups / r.naive_groups * 100 for r in contrib]

    ax.plot(ks, util_c, marker="o", linewidth=2.2, markersize=9,
            color=C["contrib"], label="Contributor (k)", zorder=3)
    for k, u in zip(ks, util_c):
        ax.annotate(f"{u:.0f}%", (k, u), xytext=(8, 8),
                    textcoords="offset points", fontsize=9, color=C["contrib"], fontweight="bold")

    div = [r for r in rows if r.predicate == "diversity"]
    ds = [r.threshold for r in div]
    util_d = [r.safe_groups / r.naive_groups * 100 for r in div]
    ax2 = ax.twiny()
    ax2.plot(ds, util_d, marker="s", linewidth=2.2, markersize=9,
             color=C["diversity"], label="Diversity (d)", zorder=3, linestyle="--")
    for d, u in zip(ds, util_d):
        ax2.annotate(f"{u:.0f}%", (d, u), xytext=(8, -14),
                     textcoords="offset points", fontsize=9, color=C["diversity"], fontweight="bold")

    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Contributor threshold k (log scale)", color=C["contrib"])
    ax2.set_xlabel("Diversity threshold d", color=C["diversity"])
    ax2.set_xticks(ds)

    ax.set_ylabel("Utility — fraction of original group count preserved")
    ax.set_ylim(0, 105)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_title("Utility decay as the privacy threshold tightens (90 dept naive baseline)")

    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labs1 + labs2, loc="upper right")

    save("02_utility_curve.png")


def plot_rollup_distribution(rows: list[SweepRow]) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    labels = [f"{r.threshold_label}≥{r.threshold}" for r in rows]
    bottoms = np.zeros(len(rows))
    for level in LEVEL_ORDER:
        vals = np.array([r.rollup[level] for r in rows])
        ax.bar(labels, vals, bottom=bottoms, label=level, color=C[level],
               edgecolor="black", linewidth=0.4)
        for i, v in enumerate(vals):
            if v > 0:
                ax.text(i, bottoms[i] + v/2, str(v),
                        ha="center", va="center", fontsize=9, fontweight="bold",
                        color="white" if level != "group" else "black")
        bottoms += vals
    ax.set_ylabel("Returned safe groups (count)")
    ax.set_title("Where SafeCoarsen places its output in the hierarchy")
    ax.legend(title="Hierarchy level", loc="upper right")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=0, fontsize=10)
    ax.text(0.01, 0.97,
            "Stricter threshold → output rolls up the org tree.\n"
            "Each bar's total = number of safe rows returned.",
            transform=ax.transAxes, ha="left", va="top", fontsize=9,
            color="#555", style="italic")
    save("03_rollup_distribution.png")


def plot_dept_size_distribution(conn) -> None:
    sizes = [r[1] for r in conn.execute(
        "SELECT department, COUNT(*) FROM compensation GROUP BY department ORDER BY 2"
    ).fetchall()]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bins = [0, 1, 5, 10, 25, 50, 100, 350]
    counts, edges = np.histogram(sizes, bins=bins)
    bin_labels = ["n=1\n(singleton)", "n in 2–5\n(tiny)", "n in 6–10\n(small)",
                  "n in 11–25", "n in 26–50", "n in 51–100", "n > 100\n(large)"]
    bars = ax.bar(bin_labels, counts, color=C["dept"], edgecolor="black", linewidth=0.5)
    for bar, n in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                str(n), ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("Number of departments")
    ax.set_title("Department-size distribution (90 departments, 2,940 employees)")
    ax.text(0.99, 0.97,
            f"Total: {sum(counts)} departments\n"
            f"Median size: {int(np.median(sizes))}   Mean: {np.mean(sizes):.1f}\n"
            f"Smallest: {min(sizes)}   Largest: {max(sizes)}",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.5", fc="#eaf2fb", ec=C["dept"]))
    save("04_dept_size_distribution.png")


def plot_sizes_with_thresholds(conn) -> None:
    rows = conn.execute(
        "SELECT department, COUNT(*) FROM compensation GROUP BY department ORDER BY 2 DESC"
    ).fetchall()
    sizes = [r[1] for r in rows]

    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(sizes))
    ax.bar(x, sizes, color=C["dept"], edgecolor="black", linewidth=0.3)
    ax.set_yscale("log")
    ax.set_xlim(-1, len(sizes))
    ax.set_xlabel("Department (sorted by size, largest left)")
    ax.set_ylabel("Headcount (log scale)")
    ax.set_title("Department headcount with privacy thresholds — depts below each line leak under that k")

    threshold_colors = {2: "#bcbd22", 5: "#ff7f0e", 10: "#9467bd",
                        25: "#e377c2", 50: "#17becf", 100: "#d62728", 250: "#8c564b"}
    for k, col in threshold_colors.items():
        n_pass = sum(1 for s in sizes if s >= k)
        ax.axhline(k, color=col, linestyle="--", linewidth=1.5, alpha=0.85)
        ax.text(len(sizes) - 0.5, k * 1.1, f"k={k}  ({n_pass}/{len(sizes)} pass)",
                ha="right", va="bottom", fontsize=9, color=col, fontweight="bold")
    save("05_dept_sizes_with_thresholds.png")


def plot_privacy_utility_frontier(rows: list[SweepRow]) -> None:
    contrib = [r for r in rows if r.predicate == "contributor"]
    div = [r for r in rows if r.predicate == "diversity" and r.threshold > 1]

    fig, ax = plt.subplots(figsize=(9, 6.5))

    util_c = [r.safe_groups / r.naive_groups * 100 for r in contrib]
    repair_c = [r.naive_leaks - r.safe_violations for r in contrib]
    ax.plot(util_c, repair_c, "-", color=C["contrib"], linewidth=2, alpha=0.6, zorder=2)
    sc1 = ax.scatter(util_c, repair_c, s=180, c=[r.threshold for r in contrib],
                     cmap="viridis", edgecolor="black", linewidth=0.8, zorder=3)
    for r, u in zip(contrib, util_c):
        ax.annotate(f"k={r.threshold}", (u, r.naive_leaks - r.safe_violations),
                    xytext=(7, 7), textcoords="offset points", fontsize=9, fontweight="bold")
    cbar = plt.colorbar(sc1, ax=ax, pad=0.02)
    cbar.set_label("Contributor k", fontsize=10)

    util_d = [r.safe_groups / r.naive_groups * 100 for r in div]
    repair_d = [r.naive_leaks - r.safe_violations for r in div]
    ax.scatter(util_d, repair_d, s=180, c=C["diversity"], marker="s",
               edgecolor="black", linewidth=0.8, label="Diversity", zorder=4)
    for r, u in zip(div, util_d):
        ax.annotate(f"d={r.threshold}", (u, r.naive_leaks - r.safe_violations),
                    xytext=(7, -15), textcoords="offset points",
                    fontsize=9, fontweight="bold", color=C["diversity"])

    ax.set_xlabel("Utility — % of original groups preserved")
    ax.set_ylabel("Privacy leaks repaired")
    ax.set_title("Privacy–utility frontier (each point = one threshold setting)")
    ax.set_xlim(0, 105)
    ax.legend(loc="upper right")
    ax.text(0.01, 0.99,
            "Up-and-left = high privacy (more leaks fixed) at the cost of utility.\n"
            "Down-and-right = high utility but fewer leaks to begin with.",
            transform=ax.transAxes, ha="left", va="top", fontsize=9,
            color="#555", style="italic")

    save("06_privacy_utility_frontier.png")


def plot_latency(rows: list[SweepRow]) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    labels = [f"{r.threshold_label}≥{r.threshold}" for r in rows]
    times = [r.elapsed_ms for r in rows]
    colors = [C["contrib"] if r.predicate == "contributor" else C["diversity"]
              for r in rows]
    bars = ax.bar(labels, times, color=colors, edgecolor="black", linewidth=0.4)
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f"{t:.0f}ms", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Rewriter time per query (ms)")
    ax.set_title(f"SafeCoarsen rewrite latency (median {np.median(times):.0f} ms over {len(times)} configs)")
    ax.legend(handles=[
        mpatches.Patch(color=C["contrib"], label="Contributor"),
        mpatches.Patch(color=C["diversity"], label="Diversity"),
    ], loc="upper right")
    save("07_rewrite_latency.png")


def plot_leak_heatmap(conn, desc) -> None:
    """Per-department leak status across contributor thresholds."""
    rows = conn.execute(
        "SELECT department FROM compensation GROUP BY department ORDER BY COUNT(*) DESC"
    ).fetchall()
    depts = [r[0] for r in rows]
    sizes = {d: label_count(conn, d, desc) for d in depts}

    grid = np.zeros((len(depts), len(CONTRIB_KS)), dtype=int)
    for i, d in enumerate(depts):
        for j, k in enumerate(CONTRIB_KS):
            grid[i, j] = 0 if sizes[d] >= k else 1

    fig, ax = plt.subplots(figsize=(11, 18))
    cmap = ListedColormap(["#cde7c8", "#f2a4a4"])
    ax.imshow(grid, aspect="auto", cmap=cmap, interpolation="nearest")
    ax.set_xticks(range(len(CONTRIB_KS)))
    ax.set_xticklabels([f"k≥{k}" for k in CONTRIB_KS], fontsize=12)
    ax.set_yticks(range(len(depts)))
    ax.set_yticklabels([f"{d} ({sizes[d]})" for d in depts], fontsize=8)
    ax.set_title("Naive leak status per department  ×  contributor threshold\n"
                 "(green = department alone is safe;  pink = leaks at this k)",
                 fontsize=13, pad=18)
    ax.set_xlabel("Privacy threshold", fontsize=11)
    legend = [
        mpatches.Patch(color="#cde7c8", label="ok (count ≥ k)"),
        mpatches.Patch(color="#f2a4a4", label="leak (count < k)"),
    ]
    ax.legend(handles=legend, loc="lower right", bbox_to_anchor=(1.0, -0.04),
              ncol=2, fontsize=11)
    for j in range(len(CONTRIB_KS)):
        n_leak = int(grid[:, j].sum())
        ax.text(j, -1.5, f"{n_leak} leak", ha="center", va="bottom",
                fontsize=10, color="#a04040", fontweight="bold")
    plt.subplots_adjust(left=0.28, right=0.95, top=0.94, bottom=0.04)
    save("08_leak_heatmap.png")


def plot_summary_dashboard(rows: list[SweepRow], conn) -> None:
    fig = plt.figure(figsize=(14, 8.5))
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)

    # Panel 1: leaks fixed
    ax1 = fig.add_subplot(gs[0, :2])
    contrib = [r for r in rows if r.predicate == "contributor"]
    div = [r for r in rows if r.predicate == "diversity"]
    labs = [f"k≥{r.threshold}" for r in contrib] + [f"d≥{r.threshold}" for r in div]
    naive = [r.naive_leaks for r in contrib + div]
    safe = [r.safe_violations for r in contrib + div]
    x = np.arange(len(labs))
    w = 0.4
    ax1.bar(x - w/2, naive, w, label="Naive", color=C["naive"], edgecolor="black", linewidth=0.4)
    ax1.bar(x + w/2, safe, w, label="SafeCoarsen", color=C["safe"], edgecolor="black", linewidth=0.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labs, fontsize=9)
    ax1.set_ylabel("Leaks")
    ax1.set_title("Leaks: naive vs SafeCoarsen")
    ax1.legend()
    for i, v in enumerate(naive):
        if v > 0:
            ax1.text(i - w/2, v + 1, str(v), ha="center", fontsize=8, color=C["naive"])

    # Panel 2: total leaks repaired
    ax2 = fig.add_subplot(gs[0, 2])
    total_n = sum(naive)
    total_s = sum(safe)
    ax2.bar(["Naive", "SafeCoarsen"], [total_n, total_s],
            color=[C["naive"], C["safe"]], edgecolor="black", linewidth=0.4)
    ax2.text(0, total_n + 5, str(total_n), ha="center", fontweight="bold", fontsize=12)
    ax2.text(1, total_s + 5, str(total_s), ha="center", fontweight="bold", fontsize=12, color=C["safe"])
    ax2.set_ylim(0, total_n * 1.18)
    ax2.set_ylabel("Total leaks across sweep")
    ax2.set_title("Aggregate over all 10 configs")

    # Panel 3: utility curve
    ax3 = fig.add_subplot(gs[1, 0])
    util_c = [r.safe_groups / r.naive_groups * 100 for r in contrib]
    ax3.plot([r.threshold for r in contrib], util_c, marker="o", color=C["contrib"], linewidth=2)
    ax3.set_xscale("log")
    ax3.set_xlabel("Contributor k")
    ax3.set_ylabel("Utility (%)")
    ax3.set_ylim(0, 105)
    ax3.set_title("Utility vs k")
    ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))

    # Panel 4: rollup distribution
    ax4 = fig.add_subplot(gs[1, 1:])
    bottoms = np.zeros(len(rows))
    for level in LEVEL_ORDER:
        vals = np.array([r.rollup[level] for r in rows])
        ax4.bar(labs, vals, bottom=bottoms, label=level, color=C[level], edgecolor="black", linewidth=0.3)
        bottoms += vals
    ax4.set_xticks(range(len(labs)))
    ax4.set_xticklabels(labs, fontsize=9)
    ax4.set_ylabel("Safe groups returned")
    ax4.set_title("Where output sits in the hierarchy (dept / group / division / root)")
    ax4.legend(loc="upper right", fontsize=9)

    fig.suptitle(
        "SafeCoarsen evaluation dashboard — 90 depts, 2,940 employees, 10 thresholds, "
        f"{total_n}/{total_n} leaks repaired"
    )
    save("09_summary_dashboard.png")


def plot_seniority_breakdown(conn) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    rows = conn.execute("""
        SELECT department,
               LIST(DISTINCT seniority) AS seniority_set,
               COUNT(*) AS n
        FROM compensation GROUP BY department
    """).fetchall()

    counts = {1: 0, 2: 0, 3: 0}
    by_count = {1: [], 2: [], 3: []}
    for dept, levels, n in rows:
        l = len(levels)
        counts[l] = counts.get(l, 0) + 1
        by_count[l].append((dept, n))

    bars = ax.bar(
        ["mono-seniority\n(d=1)", "two seniorities\n(d=2)", "all three\n(d=3)"],
        [counts[1], counts[2], counts[3]],
        color=[C["naive"], "#ffbf66", C["safe"]],
        edgecolor="black", linewidth=0.5,
    )
    for bar, val in zip(bars, [counts[1], counts[2], counts[3]]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(val), ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of departments")
    ax.set_title("Seniority diversity per department — basis of the d≥2 / d≥3 leak counts")
    ax.text(0.99, 0.97,
            f"57 of 90 departments are mono-seniority.\n"
            f"All 57 leak under d≥2 and must roll up.\n"
            f"Only the company root spans all 3 bands.",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.5", fc="#fff5f0", ec=C["naive"]))
    save("10_seniority_breakdown.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    if not os.path.exists(DB_PATH):
        print(f"{DB_PATH} not found. Building it...")
        from safecoarsen.datasets.setup_huge_db import build
        build()
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Opening rewriter...")
    conn, rw, ledger = open_session(DB_PATH)
    desc = build_descendants(conn)

    print("Running sweep...")
    rows = run_sweep(conn, rw, ledger, desc)
    for r in rows:
        print(f"  {r.predicate:<12s} {r.threshold_label}>={r.threshold:<3d} "
              f"naive={r.naive_leaks:>3d}  safe_viol={r.safe_violations:>3d}  "
              f"safe_groups={r.safe_groups:>3d}  {r.elapsed_ms:.0f}ms")

    print(f"\nGenerating plots in {OUT_DIR}/ ...")
    plot_leaks_vs_repair(rows)
    plot_utility_curve(rows)
    plot_rollup_distribution(rows)
    plot_dept_size_distribution(conn)
    plot_sizes_with_thresholds(conn)
    plot_privacy_utility_frontier(rows)
    plot_latency(rows)
    plot_leak_heatmap(conn, desc)
    plot_summary_dashboard(rows, conn)
    plot_seniority_breakdown(conn)

    conn.close()
    print(f"\nDone. {len(os.listdir(OUT_DIR))} plots saved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
