"""app.py — Streamlit demo of SafeCoarsen.

Five-step wizard:
    1. Setup       — meet the database and the problem
    2. The Failure — see the leak in raw SQL output
    3. The System  — what SafeCoarsen does
    4. The Fix     — same query, repaired output, side by side
    5. Try It      — open chat with the LLM agent

Run:
    streamlit run app.py
"""
from __future__ import annotations

import io
import os
from contextlib import redirect_stdout

import duckdb
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from safecoarsen.paths import ENV_FILE
load_dotenv(ENV_FILE)

# Reuse the LLM-free rewriter setup + helpers from make_plots.py
from safecoarsen.visualization import (
    open_session, build_descendants, swap_policy, set_thresholds,
    label_count, label_seniority, filter_suppressed, classify_label,
    REF_SQL,
)

from safecoarsen.paths import DATA_DIR, IMAGE_DIR
from safecoarsen.demo_runtime import create_demo_connection

DB_PATH = str(DATA_DIR / "demo_huge.duckdb")

# ---------------------------------------------------------------------------
# Page config + styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="SafeCoarsen Demo",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stMetric { background: #f7f9fc; border-radius: 8px; padding: 0.8rem 1rem;
                border-left: 4px solid #4c78a8; }
    .stMetric label { font-weight: 600; color: #555; }
    .leak-badge { background: #ffe5e5; color: #b00020; padding: 2px 8px;
                  border-radius: 4px; font-weight: bold; font-size: 0.85rem; }
    .safe-badge { background: #e5f5e5; color: #006400; padding: 2px 8px;
                  border-radius: 4px; font-weight: bold; font-size: 0.85rem; }
    .step-pill { display: inline-block; background: #4c78a8; color: white;
                 padding: 4px 12px; border-radius: 12px; font-size: 0.8rem;
                 margin-bottom: 0.5rem; font-weight: 600; }
    .callout-bad { background: #fff5f5; border-left: 4px solid #d62728;
                   padding: 1rem; border-radius: 4px; margin: 1rem 0; }
    .callout-good { background: #f0fdf4; border-left: 4px solid #2ca02c;
                    padding: 1rem; border-radius: 4px; margin: 1rem 0; }
    .callout-info { background: #f0f8ff; border-left: 4px solid #4c78a8;
                    padding: 1rem; border-radius: 4px; margin: 1rem 0; }
    code { font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Per-visitor resources
# ---------------------------------------------------------------------------

def _bootstrap():
    """Keep walkthrough state and its writable database private to this visitor."""
    if not os.path.exists(DB_PATH):
        st.error(f"`{DB_PATH}` not found. Run `python -m safecoarsen.datasets.setup_huge_db` first.")
        st.stop()

    if "_walkthrough_bundle" not in st.session_state:
        conn = create_demo_connection(DB_PATH)
        conn, rw, ledger = open_session(DB_PATH, connection=conn)
        st.session_state._walkthrough_bundle = (conn, rw, ledger, build_descendants(conn))
    return st.session_state._walkthrough_bundle


def get_rewriter():
    return _bootstrap()


def get_llm_session():
    if "_chat_session" not in st.session_state:
        from safecoarsen.agent import Text2SQLSession

        conn = create_demo_connection(DB_PATH)
        try:
            st.session_state._chat_session = Text2SQLSession(DB_PATH, connection=conn)
        except Exception:
            conn.close()
            raise
    return st.session_state._chat_session


@st.cache_data
def get_db_overview():
    conn, _, _, _ = get_rewriter()
    n_dept = conn.execute(
        "SELECT COUNT(DISTINCT department) FROM compensation"
    ).fetchone()[0]
    n_emp = conn.execute("SELECT COUNT(*) FROM compensation").fetchone()[0]
    n_div = conn.execute(
        "SELECT COUNT(*) FROM dept_hierarchy WHERE parent = 'Acme Corp'"
    ).fetchone()[0]
    n_singletons = conn.execute(
        "SELECT COUNT(*) FROM (SELECT department FROM compensation "
        "GROUP BY department HAVING COUNT(*) = 1)"
    ).fetchone()[0]
    n_mono = conn.execute(
        "SELECT COUNT(*) FROM (SELECT department FROM compensation "
        "GROUP BY department HAVING COUNT(DISTINCT seniority) = 1)"
    ).fetchone()[0]
    return {
        "n_dept": n_dept, "n_emp": n_emp, "n_div": n_div,
        "n_singletons": n_singletons, "n_mono": n_mono,
    }


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "step" not in st.session_state:
    st.session_state.step = 1
if "predicate" not in st.session_state:
    st.session_state.predicate = "contributor"
if "k" not in st.session_state:
    st.session_state.k = 25
if "d" not in st.session_state:
    st.session_state.d = 2


# ---------------------------------------------------------------------------
# Sidebar nav
# ---------------------------------------------------------------------------

STEPS = [
    "1 — Setup",
    "2 — The Failure",
    "3 — The System",
    "4 — The Fix",
    "5 — Try It Yourself",
]

with st.sidebar:
    st.markdown("# 🔒 SafeCoarsen")
    st.caption("Privacy-preserving analytics demo")
    st.divider()

    st.markdown("**The 5-step walkthrough**")
    selected = st.radio(
        "Navigate",
        STEPS,
        index=st.session_state.step - 1,
        label_visibility="collapsed",
    )
    st.session_state.step = STEPS.index(selected) + 1

    st.divider()

    # Privacy controls (visible everywhere — they drive the demo)
    st.markdown("**Privacy policy**")
    pred = st.radio(
        "Predicate",
        ["contributor", "diversity"],
        index=0 if st.session_state.predicate == "contributor" else 1,
        format_func=lambda x: f"Contributor (k-anon)" if x == "contributor"
        else f"Diversity (l-div)",
        key="_predicate_radio",
    )
    st.session_state.predicate = pred

    if pred == "contributor":
        st.session_state.k = st.select_slider(
            "k threshold (min group size)",
            options=[2, 5, 10, 25, 50, 100, 250],
            value=st.session_state.k,
        )
    else:
        st.session_state.d = st.select_slider(
            "d threshold (min seniority levels)",
            options=[1, 2, 3],
            value=st.session_state.d,
        )

    st.divider()
    st.caption("Synthetic HR compensation data")
    overview = get_db_overview()
    st.caption(f"{overview['n_dept']} departments • {overview['n_emp']:,} employees")


# ---------------------------------------------------------------------------
# Helpers used by multiple pages
# ---------------------------------------------------------------------------

def current_threshold():
    if st.session_state.predicate == "contributor":
        return ("k", st.session_state.k, label_count)
    return ("d", st.session_state.d, label_seniority)


def naive_dataframe(conn, desc, threshold_label, threshold, metric_fn) -> pd.DataFrame:
    rows = conn.execute(REF_SQL).fetchall()
    records = []
    for r in rows:
        label = str(r[0])
        avg = float(r[1]) if r[1] is not None else 0.0
        m = metric_fn(conn, label, desc)
        records.append({
            "department": label,
            threshold_label: m,
            "avg_salary": avg,
            "leaks": m < threshold,
        })
    df = pd.DataFrame(records).sort_values([threshold_label, "department"])
    return df


def safe_dataframe(conn, rw, ledger, desc, threshold_label, threshold, metric_fn) -> pd.DataFrame:
    if st.session_state.predicate == "contributor":
        swap_policy(rw, "contributor")
        set_thresholds(conn, k=st.session_state.k, d=1)
    else:
        swap_policy(rw, "diversity")
        set_thresholds(conn, k=1, d=st.session_state.d)
    ledger.reset("plots")

    try:
        rewritten = rw.transform_query(REF_SQL)
        rows = filter_suppressed(rw.conn.execute(rewritten).fetchall())
    except Exception as e:
        return pd.DataFrame(), f"Error: {e}", ""

    real_depts = {r[0] for r in conn.execute(
        "SELECT DISTINCT department FROM compensation"
    ).fetchall()}
    records = []
    for r in rows:
        label = str(r[0])
        avg = float(r[1]) if r[1] is not None else 0.0
        m = metric_fn(conn, label, desc)
        lvl = classify_label(conn, label, real_depts)
        records.append({
            "label": label,
            threshold_label: m,
            "avg_salary": avg,
            "level": lvl,
        })
    df = pd.DataFrame(records).sort_values([threshold_label, "label"], ascending=[False, True])
    return df, None, rewritten


def style_naive(df, threshold_label):
    def colorize(row):
        bg = "background-color: #ffe5e5" if row["leaks"] else "background-color: #f0fdf4"
        return [bg] * len(row)
    return (
        df.style
        .apply(colorize, axis=1)
        .format({
            threshold_label: "{:d}",
            "avg_salary": "${:,.0f}",
        })
        .hide(axis="index")
    )


def style_safe(df, threshold_label):
    level_colors = {
        "dept": "#eaf2fb",
        "group": "#fff2e0",
        "division": "#e8f5e9",
        "root": "#f3e8ff",
    }
    def colorize(row):
        bg = level_colors.get(row["level"], "#ffffff")
        return [f"background-color: {bg}"] * len(row)
    return (
        df.style
        .apply(colorize, axis=1)
        .format({
            threshold_label: "{:d}",
            "avg_salary": "${:,.0f}",
        })
        .hide(axis="index")
    )


# ---------------------------------------------------------------------------
# Page 1 — Setup
# ---------------------------------------------------------------------------

def page_setup():
    st.markdown('<span class="step-pill">STEP 1 / 5</span>', unsafe_allow_html=True)
    st.title("🔒 SafeCoarsen — Privacy-Preserving Analytics")
    st.markdown(
        "##### Let analysts ask salary questions over an HR database "
        "without exposing individuals."
    )

    conn, _, _, _ = get_rewriter()
    o = get_db_overview()

    st.markdown("### The setting")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Departments", o["n_dept"])
    c2.metric("Employees", f"{o['n_emp']:,}")
    c3.metric("Divisions", o["n_div"])
    c4.metric("Singleton depts", o["n_singletons"], help="1-person departments — re-identifiable")
    c5.metric("Mono-seniority", o["n_mono"], help="Departments where everyone is the same level")

    st.markdown("""
    A synthetic mid-sized company. The org tree is **4 levels deep**: company → division →
    group → department. Most departments are mid-sized but the database deliberately
    contains edge cases — singleton C-suite offices, tiny research labs,
    and groups where every member sits at the same seniority band.
    """)

    st.markdown("### The query everyone wants to run")
    st.code(REF_SQL, language="sql")
    st.caption(
        "Looks innocuous. Average salary by department is a routine HR analytics question."
    )

    st.markdown("### …but it has a problem")
    st.markdown('<div class="callout-bad">', unsafe_allow_html=True)
    st.markdown(
        "**`CEO Office`** is a one-person department. "
        "If we run the SQL above and return the row to a user, **`AVG(salary)` for CEO Office "
        "is literally the CEO's salary**. We have just disclosed pay data about an identifiable individual."
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### What's in the database")
    rows = conn.execute("""
        SELECT department, COUNT(*) AS n
        FROM compensation
        GROUP BY department
        ORDER BY n DESC
    """).fetchall()
    sizes_df = pd.DataFrame(rows, columns=["department", "headcount"])

    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.image(str(IMAGE_DIR / "04_dept_size_distribution.png"),
                 caption="Department size distribution across all 90 departments")
    with col_b:
        st.markdown("**Largest departments**")
        st.dataframe(sizes_df.head(10), hide_index=True, use_container_width=True)
        st.markdown("**Smallest departments**")
        st.dataframe(sizes_df.tail(10), hide_index=True, use_container_width=True)

    st.markdown("---")
    if st.button("**See what happens without privacy →**", type="primary",
                 use_container_width=True):
        st.session_state.step = 2
        st.rerun()


# ---------------------------------------------------------------------------
# Page 2 — The Failure
# ---------------------------------------------------------------------------

def page_failure():
    st.markdown('<span class="step-pill">STEP 2 / 5</span>', unsafe_allow_html=True)
    st.title("🚨 The Failure")
    st.markdown("##### Here's what a naive HR analyst would see — and what they'd accidentally leak.")

    conn, rw, ledger, desc = get_rewriter()
    threshold_label, threshold, metric_fn = current_threshold()

    if st.session_state.predicate == "contributor":
        policy_text = (
            f"**Contributor threshold (k = {threshold})**: "
            f"every returned group must contain at least {threshold} distinct employees, "
            "otherwise an attacker could re-identify them."
        )
    else:
        policy_text = (
            f"**Subgroup diversity (d = {threshold})**: "
            f"every returned group must contain at least {threshold} distinct seniority "
            "levels, otherwise the seniority of every person in the group is exposed."
        )
    st.markdown(f'<div class="callout-info">{policy_text}</div>', unsafe_allow_html=True)

    st.markdown("### The query")
    st.code(REF_SQL, language="sql")
    st.caption("Run as raw SQL — no privacy layer.")

    df = naive_dataframe(conn, desc, threshold_label, threshold, metric_fn)
    n_total = len(df)
    n_leak = int(df["leaks"].sum())
    leak_pct = (n_leak * 100) // max(n_total, 1)

    # Who's exposed?
    leaked_individuals = int(df.loc[df["leaks"], threshold_label].sum()) \
        if st.session_state.predicate == "contributor" else 0

    st.markdown("### What naive SQL returns")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows returned", n_total)
    c2.metric("Rows that leak", n_leak,
              delta=f"{leak_pct}% of output",
              delta_color="inverse")
    if st.session_state.predicate == "contributor":
        c3.metric("Individuals exposed", leaked_individuals,
                  help="Sum of headcounts in leaking groups")
    else:
        c3.metric("Mono-seniority leaks", n_leak,
                  help="Departments revealing everyone's seniority")

    if n_leak == 0:
        st.markdown(
            '<div class="callout-good">No leaks at this threshold — every department '
            'already satisfies the policy. Try tightening it in the sidebar.</div>',
            unsafe_allow_html=True,
        )
    else:
        # Specific worst offender call-out
        worst = df.iloc[0]
        if st.session_state.predicate == "contributor" and worst[threshold_label] == 1:
            st.markdown(
                f'<div class="callout-bad">'
                f'<b>Worst offender:</b> <code>{worst["department"]}</code> '
                f'has <b>1 employee</b>, average salary '
                f'<b>${worst["avg_salary"]:,.0f}</b>. '
                f"That row reveals exactly one person's pay.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="callout-bad">'
                f'<b>Worst offender:</b> <code>{worst["department"]}</code> '
                f'with {threshold_label}={worst[threshold_label]}. '
                f'Below threshold of {threshold}.</div>',
                unsafe_allow_html=True,
            )

    st.markdown("**Naive output** — red rows leak, green rows are safe:")
    st.dataframe(
        style_naive(df, threshold_label).format({"avg_salary": "${:,.0f}"}),
        use_container_width=True,
        height=420,
    )

    st.markdown("---")
    col_back, col_next = st.columns(2)
    with col_back:
        if st.button("← Back", use_container_width=True):
            st.session_state.step = 1
            st.rerun()
    with col_next:
        if st.button(f"**See how SafeCoarsen catches this →**",
                     type="primary", use_container_width=True):
            st.session_state.step = 3
            st.rerun()


# ---------------------------------------------------------------------------
# Page 3 — The System
# ---------------------------------------------------------------------------

def page_system():
    st.markdown('<span class="step-pill">STEP 3 / 5</span>', unsafe_allow_html=True)
    st.title("🛡️ The System: SafeCoarsen")
    st.markdown(
        "##### A query rewriter sitting between the agent and the database. "
        "The agent never knows it's there."
    )

    st.markdown("### Pipeline")
    st.markdown("""
```
   ┌─────────────┐   SQL    ┌──────────────┐   safe SQL   ┌──────────┐
   │  LLM agent  │ ───────▶ │ SafeCoarsen  │ ───────────▶ │ DuckDB   │
   │  (GPT-4o)   │          │   rewriter   │              │          │
   └─────────────┘          └──────────────┘              └──────────┘
                                   │
                                   ▼
                          ┌────────────────┐
                          │ dept_hierarchy │   merge groups upward
                          │  (org tree)    │   until predicate holds
                          └────────────────┘
```
    """)

    st.markdown("### How the rewriter decides what's safe")
    cols = st.columns(2)
    with cols[0]:
        st.markdown("#### Contributor (k-anonymity-like)")
        st.markdown("""
- A group is **safe** if `COUNT(DISTINCT employee) >= k`.
- A group that fails is **merged with siblings** in the org tree.
- Merging continues up the hierarchy until either:
  - the merged group has ≥ k employees → **return rolled-up label**
  - or even the root fails → **suppress (KILL)**
        """)
    with cols[1]:
        st.markdown("#### Diversity (l-diversity-like)")
        st.markdown("""
- A group is **safe** if `COUNT(DISTINCT seniority) >= d`.
- All-junior or all-senior departments fail at d ≥ 2.
- Same merge-upward logic, but tracking seniority sets instead of counts.
- The root usually has all 3 bands → safe terminal point.
        """)

    st.markdown("### What SafeCoarsen will rewrite the query to")
    conn, rw, ledger, desc = get_rewriter()
    threshold_label, threshold, _ = current_threshold()

    if st.session_state.predicate == "contributor":
        swap_policy(rw, "contributor")
        set_thresholds(conn, k=st.session_state.k, d=1)
    else:
        swap_policy(rw, "diversity")
        set_thresholds(conn, k=1, d=st.session_state.d)
    ledger.reset("plots")

    try:
        rewritten = rw.transform_query(REF_SQL)
        st.markdown("**Original SQL** (what the agent emitted):")
        st.code(REF_SQL, language="sql")
        st.markdown(
            f"**Rewritten SQL** (after SafeCoarsen, with policy "
            f"`{st.session_state.predicate}` `{threshold_label} >= {threshold}`):"
        )
        st.code(rewritten, language="sql")
        st.caption(
            "Note the joins against `dept_hierarchy` and the filter clauses — "
            "these enforce the merge-up-the-tree behavior."
        )
    except Exception as e:
        st.error(f"Rewrite failed: {e}")

    st.markdown("---")
    col_back, col_next = st.columns(2)
    with col_back:
        if st.button("← Back to the failure", use_container_width=True):
            st.session_state.step = 2
            st.rerun()
    with col_next:
        if st.button("**Now see the fix →**", type="primary",
                     use_container_width=True):
            st.session_state.step = 4
            st.rerun()


# ---------------------------------------------------------------------------
# Page 4 — The Fix
# ---------------------------------------------------------------------------

def page_fix():
    st.markdown('<span class="step-pill">STEP 4 / 5</span>', unsafe_allow_html=True)
    st.title("✅ The Fix")
    st.markdown("##### Same query, same engine, same data. Just routed through SafeCoarsen.")

    conn, rw, ledger, desc = get_rewriter()
    threshold_label, threshold, metric_fn = current_threshold()

    naive_df = naive_dataframe(conn, desc, threshold_label, threshold, metric_fn)
    safe_df, err, rewritten = safe_dataframe(
        conn, rw, ledger, desc, threshold_label, threshold, metric_fn
    )

    if err:
        st.error(err)
        return

    n_total = len(naive_df)
    n_leak = int(naive_df["leaks"].sum())
    n_safe = len(safe_df)
    n_safe_violations = int((safe_df[threshold_label] < threshold).sum()) if not safe_df.empty else 0
    utility = (n_safe * 100) // max(n_total, 1)

    # Headline metrics
    st.markdown("### Headline")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Naive leaks", n_leak)
    c2.metric("After SafeCoarsen", n_safe_violations,
              delta=f"-{n_leak - n_safe_violations}",
              delta_color="inverse")
    c3.metric("Utility preserved", f"{utility}%",
              help=f"{n_safe} of {n_total} groups returned")
    c4.metric("Rows merged up the tree",
              n_safe - (safe_df["level"] == "dept").sum() if not safe_df.empty else 0,
              help="Returned labels that aren't real departments")

    if n_leak > 0 and n_safe_violations == 0:
        st.markdown(
            f'<div class="callout-good">'
            f'<b>{n_leak} privacy leaks repaired. 0 violations in safe output. '
            f'{utility}% utility preserved.</b><br>'
            f'The agent never knew this happened — it just ran the same SQL.'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Side by side")
    col_n, col_s = st.columns(2)
    with col_n:
        st.markdown("**Naive (raw SQL)** — every red row leaks:")
        st.dataframe(
            style_naive(naive_df, threshold_label).format({"avg_salary": "${:,.0f}"}),
            use_container_width=True,
            height=480,
        )
        st.caption(f"{n_total} groups, {n_leak} leaks")

    with col_s:
        st.markdown("**SafeCoarsen output** — colored by hierarchy level:")
        if safe_df.empty:
            st.warning("Policy too strict — no safe output at this threshold.")
        else:
            st.dataframe(
                style_safe(safe_df, threshold_label).format({"avg_salary": "${:,.0f}"}),
                use_container_width=True,
                height=480,
            )
            level_counts = safe_df["level"].value_counts().to_dict()
            counts_str = " · ".join(
                f"{level_counts.get(l, 0)} {l}"
                for l in ["dept", "group", "division", "root"]
            )
            st.caption(f"{n_safe} groups · {counts_str}")

    # Rewritten SQL collapsed
    with st.expander("Show the rewritten SQL"):
        st.code(rewritten, language="sql")

    # Where it sits in the hierarchy
    st.markdown("### Where the safe output sits in the hierarchy")
    st.image(str(IMAGE_DIR / "03_rollup_distribution.png"),
             caption="Stricter threshold → SafeCoarsen output rolls up the org tree.")

    st.markdown("### How this scales across thresholds")
    st.image(str(IMAGE_DIR / "01_leaks_vs_safecoarsen.png"),
             caption="Across the 10-point sweep on this DB: 499 naive leaks → 0 violations.")

    st.markdown("---")
    col_back, col_next = st.columns(2)
    with col_back:
        if st.button("← Back to the system", use_container_width=True):
            st.session_state.step = 3
            st.rerun()
    with col_next:
        if st.button("**Try your own question →**", type="primary",
                     use_container_width=True):
            st.session_state.step = 5
            st.rerun()


# ---------------------------------------------------------------------------
# Page 5 — Try It Yourself
# ---------------------------------------------------------------------------

def page_try():
    st.markdown('<span class="step-pill">STEP 5 / 5</span>', unsafe_allow_html=True)
    st.title("💬 Try It Yourself")
    st.markdown(
        "##### Ask a natural-language question. The LLM agent translates it to SQL, "
        "SafeCoarsen rewrites it, and you see what an analyst at your role would see."
    )

    if not os.environ.get("OPENAI_API_KEY"):
        st.info("Live chat is not enabled for this demo. Use the first four steps "
                "to explore privacy policies and compare the query results.")
        return

    session = get_llm_session()
    if session is None:
        st.error("Could not initialise LLM session.")
        return

    col_a, col_b = st.columns([1, 3])
    with col_a:
        st.markdown("**Role**")
        role = st.radio(
            "role",
            ["vp", "associate", "intern"],
            label_visibility="collapsed",
            help="Maps to k_threshold: vp=1, associate=5, intern=10",
        )
        if role != session.role:
            session.set_role(role)

        st.markdown("**Predicate**")
        pred = st.radio(
            "predicate",
            ["contributor", "diversity"],
            label_visibility="collapsed",
        )
        if pred != session.predicate:
            session.set_predicate(pred)

    with col_b:
        st.markdown("**Question**")
        question = st.text_input(
            "question",
            value="What is the average salary in each department?",
            label_visibility="collapsed",
            placeholder="e.g. How many employees are in each department?",
        )

    examples = [
        "What is the average salary in each department?",
        "How many employees are in each department?",
        "Which departments earn the most on average?",
    ]
    cols = st.columns(len(examples))
    for c, ex in zip(cols, examples):
        if c.button(ex, use_container_width=True):
            question = ex

    if st.button("**Run query**", type="primary", use_container_width=True):
        with st.spinner("Asking the agent..."):
            from safecoarsen.agent import AgentState
            initial: AgentState = {
                "question": question,
                "sql": "",
                "rewritten_sql": "",
                "results": [],
                "error": None,
                "role": session.role,
                "k": session.k,
            }
            with redirect_stdout(io.StringIO()):
                final = session.graph.invoke(initial)

        if final.get("error") == "NOT_ANALYTICAL":
            st.warning("The agent decided this isn't an analytical question. "
                       "Try asking about salaries, headcounts, or departments.")
            return
        if final.get("error"):
            st.error(f"Error: {final['error']}")
            return

        st.markdown("### Pipeline")

        st.markdown("**1. Generated SQL**")
        st.code(final.get("sql", ""), language="sql")

        st.markdown("**2. Rewritten SQL** (after SafeCoarsen)")
        st.code(final.get("rewritten_sql", ""), language="sql")

        st.markdown("**3. Safe results**")
        rows = filter_suppressed(final.get("results", []))
        if not rows:
            st.warning("No safe rows returned at this policy level.")
            return

        n_cols = max(len(r) for r in rows)
        cols_names = ["label"] + [f"col_{i}" for i in range(1, n_cols)]
        df = pd.DataFrame(rows, columns=cols_names[:n_cols])
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.markdown(
            f'<div class="callout-good">'
            f'Returned {len(rows)} rows under role <b>{session.role.upper()}</b> '
            f'(k_threshold={session.k}) and predicate <b>{session.predicate}</b>. '
            f'The agent never saw the privacy policy — it just generated SQL.'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    if st.button("← Restart from the beginning", use_container_width=True):
        st.session_state.step = 1
        st.rerun()


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

PAGES = {
    1: page_setup,
    2: page_failure,
    3: page_system,
    4: page_fix,
    5: page_try,
}

PAGES[st.session_state.step]()
