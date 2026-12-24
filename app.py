"""Interactive privacy-policy playground with visitor-owned OpenAI keys."""

import pandas as pd
import streamlit as st

from safecoarsen.paths import DATA_DIR
from safecoarsen.playground import DemoEngine, QueryComparison, SAMPLES, generate_sql
from safecoarsen.presentation import architecture_html, stylesheet

st.set_page_config(page_title="SafeCoarsen | Privacy, in the query path", page_icon="◈", layout="wide")
st.markdown(stylesheet(), unsafe_allow_html=True)


def section(number: str, name: str):
    st.markdown(f'<div class="section-label"><span>{number}</span> / {name}</div>', unsafe_allow_html=True)


def forget_key():
    st.session_state.pop("visitor_key", None)


def result_frame(result: QueryComparison, safe: bool) -> pd.DataFrame:
    rows = result.safe_rows if safe else result.raw_rows
    counts = result.safe_counts if safe else result.raw_counts
    levels = result.safe_diversities if safe else result.raw_diversities
    values = result.safe_policy_values if safe else result.raw_policy_values
    frame = pd.DataFrame(rows, columns=result.columns)
    frame.columns = [str(column).replace("_", " ").capitalize() for column in result.columns]
    for column in frame.columns[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").round(2)
    frame.insert(1, "People", counts)
    if result.policy == "diversity":
        frame.insert(2, "Seniority levels", levels)
    frame["Policy"] = ["Pass" if value >= result.threshold else "Needs rollup" for value in values]
    if "ORDER BY" not in result.sql.upper():
        frame = frame.sort_values("People" if result.policy == "contributor" else "Seniority levels", kind="stable")
    return frame


if "sample_engine" not in st.session_state:
    st.session_state.sample_engine = DemoEngine(DATA_DIR / "demo_huge.duckdb")
    st.session_state.live_engine = DemoEngine(DATA_DIR / "demo_huge.duckdb")

st.markdown('''
<div class="product-nav">
  <div class="wordmark"><span>◈</span> SafeCoarsen</div>
  <div class="nav-links"><a href="#playground">PLAYGROUND</a><a href="#policies">POLICIES</a><a href="#architecture">ARCHITECTURE</a><a href="#live-lab">LIVE LAB</a></div>
  <div class="live-pill">INTERACTIVE DEMO</div>
</div>
<div class="hero">
  <div class="eyebrow">PRIVACY, IN THE QUERY PATH</div>
  <h1>Better answers.<br><em>Less exposure.</em></h1>
  <p>Let AI ask the question. Let the privacy layer decide the granularity.
  SafeCoarsen rewrites aggregate queries so small or low-diversity groups are
  combined into broader organizational groups before you share the answer.</p>
  <div class="hero-tags"><span>2,940 SYNTHETIC EMPLOYEES</span><span>90 DEPARTMENTS</span><span>2 ANONYMITY POLICIES</span><span>VISITOR-OWNED API KEYS</span></div>
</div>
<div class="flow-strip">
  <div class="flow-stage"><small>01 / ASK</small><b>Natural language → SQL</b></div><div class="flow-arrow">→</div>
  <div class="flow-stage active"><small>02 / ENFORCE</small><b>Check · roll up · recheck</b></div><div class="flow-arrow">→</div>
  <div class="flow-stage"><small>03 / RELEASE</small><b>Policy-checked aggregates</b></div>
</div>
<div id="playground"></div>
''', unsafe_allow_html=True)

section("01", "THE PLAYGROUND")
st.header("Move the policy. Watch the answer change.")
st.caption("Sample queries run immediately as you change the controls. No key or model request is needed.")
selection = st.segmented_control(
    "Privacy policy", ["Contributor count · k", "Seniority diversity · l"],
    default="Contributor count · k", key="policy_choice", selection_mode="single",
)
policy = "diversity" if selection == "Seniority diversity · l" else "contributor"
question_col, policy_col = st.columns([3, 2], gap="large")
with question_col:
    sample = st.selectbox("Sample question", list(SAMPLES))
with policy_col:
    if policy == "contributor":
        threshold = st.select_slider("Minimum distinct people · k", options=[2, 5, 10, 25, 50, 100, 250], value=25, key="k_threshold")
    else:
        threshold = st.select_slider("Minimum distinct seniority levels · l", options=[1, 2, 3], value=2, key="l_threshold")

if policy == "contributor":
    note_title = f"Active policy: at least {threshold} distinct people in every released group."
    note = "A department with fewer people rolls up to a larger group, division, or the company. The aggregate is recomputed at that broader scope."
else:
    note_title = f"Active policy: at least {threshold} distinct seniority levels in every released group."
    note = "A large team can still contain only one seniority level. This policy checks for a mix of junior, mid, and senior employees, and rolls up groups that lack it."
st.markdown(f'<div class="policy-note"><strong>{note_title}</strong><p>{note}</p></div>', unsafe_allow_html=True)

signature = (sample, policy, threshold)
if st.session_state.get("sample_signature") != signature or "comparison" not in st.session_state:
    try:
        st.session_state.comparison = st.session_state.sample_engine.run(SAMPLES[sample], threshold, policy)
        st.session_state.result_question = sample
        st.session_state.result_source = "Sample SQL · no model request"
        st.session_state.sample_signature = signature
    except Exception:
        st.error("This policy combination could not produce an answer. Try a different sample or threshold.")


def show_comparison(result: QueryComparison):
    symbol = "k" if result.policy == "contributor" else "l"
    lowest = min(result.safe_policy_values, default=0)
    fourth_label = "SMALLEST RELEASED GROUP" if result.policy == "contributor" else "MIN. RELEASED SENIORITY LEVELS"
    stats = [
        (len(result.raw_rows), "ORIGINAL GROUPS", ""),
        (result.small_groups, "GROUPS BELOW POLICY", "amber"),
        (len(result.safe_rows), "RELEASED GROUPS", "mint"),
        (lowest, fourth_label, "mint"),
    ]
    st.markdown('<div class="stat-grid">' + ''.join(
        f'<div class="stat {color}"><div class="value">{value}</div><div class="label">{label}</div></div>'
        for value, label, color in stats
    ) + '</div>', unsafe_allow_html=True)
    st.subheader(st.session_state.result_question)
    st.caption(f"{st.session_state.result_source} · {symbol} ≥ {result.threshold} · Every released group independently checked against the active policy")
    before, after = st.columns(2, gap="large")
    for container, safe in ((before, False), (after, True)):
        with container:
            title = "With SafeCoarsen" if safe else "Without the privacy layer"
            state = "safe" if safe else ""
            st.markdown(f'<div class="result-heading {state}"><span class="dot"></span>{title}</div>', unsafe_allow_html=True)
            st.caption("Broader groups when needed. Recomputed answers." if safe else "Original department detail. Groups below policy are marked.")
            frame = result_frame(result, safe)
            config = {name: st.column_config.NumberColumn(format="$%.2f") for name in frame.columns if "salary" in name.lower()}
            st.dataframe(frame, hide_index=True, height=275, width="stretch", column_config=config)
    with st.expander("Inspect the SQL transformation"):
        left, right = st.columns(2)
        left.caption("01 / Original SQL")
        left.code(result.sql, language="sql")
        right.caption("02 / Rewritten by SafeCoarsen")
        right.code(result.rewritten_sql, language="sql")


if "comparison" in st.session_state:
    show_comparison(st.session_state.comparison)
if st.session_state.pop("live_success", False):
    st.toast("Your question is now shown in the comparison above.", icon="✅")

st.markdown('<div id="policies"></div>', unsafe_allow_html=True)
section("02", "WHAT PRIVACY IS BEING CHECKED?")
st.header("Two policies. Two different exposure risks.")
left, right = st.columns(2, gap="large")
with left:
    st.markdown('''<div class="policy-card"><span class="symbol">k</span><h3>Contributor anonymity</h3>
    <p>The aggregate must represent at least <b>k distinct employees</b>. Small teams are combined with larger organizational groups.</p>
    <code>COUNT(DISTINCT employee_id) ≥ k</code>
    <div class="example">A 3-person team fails k = 25. A parent group with 40 distinct employees can pass.</div></div>''', unsafe_allow_html=True)
with right:
    st.markdown('''<div class="policy-card"><span class="symbol">l</span><h3>Seniority diversity</h3>
    <p>The aggregate must contain at least <b>l distinct seniority levels</b>. This checks the mix of junior, mid, and senior contributors.</p>
    <code>COUNT(DISTINCT seniority) ≥ l</code>
    <div class="example">A 50-person team of only senior employees passes k = 25 but fails l = 2.</div></div>''', unsafe_allow_html=True)
st.caption("These predicates are applied to aggregate groups. Here, l measures seniority diversity, not diversity of salary values. The layer changes the grouping and recomputes aggregates; it does not add statistical noise.")

st.markdown('<div id="architecture"></div>', unsafe_allow_html=True)
section("03", "INSIDE THE REQUEST PATH")
st.header("The model proposes. The layer enforces.")
st.caption("Explore each stage below. The diagram reflects the policy selected in the playground.")
st.iframe(architecture_html(policy, threshold), height="content", alt="Interactive SafeCoarsen architecture and policy enforcement flow")

st.markdown('<div id="live-lab"></div>', unsafe_allow_html=True)
section("04", "YOUR QUESTION. YOUR KEY.")
st.header("Take it for a live spin.")
st.markdown("Ask about department salaries or employee counts. **GPT-4o generates the SQL. "
            "SafeCoarsen applies your selected policy.** The answer appears in the comparison above.")
with st.form("live_question"):
    key_col, ask_col = st.columns([2, 3], gap="large")
    with key_col:
        visitor_key = st.text_input("Your OpenAI API key", type="password", key="visitor_key", placeholder="sk-…")
        st.caption("Session-only · billed to your OpenAI account")
    with ask_col:
        question = st.text_area("Your analytics question", placeholder="What is the average salary in each department?", max_chars=1000, height=90)
    st.caption(f"Active policy: {'distinct contributors' if policy == 'contributor' else 'distinct seniority levels'} ≥ {threshold}. "
               "Your key is sent to this app server and OpenAI, held in your session, and not written to project files.")
    submitted = st.form_submit_button("Generate → enforce → compare", type="primary")
st.button("Forget my key", on_click=forget_key)

if submitted:
    if not visitor_key.strip() or not question.strip():
        st.warning("Enter your OpenAI key and a question first.")
    else:
        try:
            with st.status("Running your question through the privacy layer…", expanded=True) as status:
                st.write("01 / Generating department-level SQL with your key")
                sql = generate_sql(question, visitor_key, st.session_state.live_engine)
                st.write("02 / Checking the policy, rewriting, and verifying released groups")
                result = st.session_state.live_engine.run(sql, threshold, policy)
                status.update(label="Policy checked. Your comparison is ready.", state="complete", expanded=False)
            st.session_state.comparison = result
            st.session_state.result_question = question
            st.session_state.result_source = "Your question · GPT-4o + SafeCoarsen"
            st.session_state.live_success = True
            st.rerun()
        except ValueError:
            st.warning("Try a department-level salary summary or employee count. A query can also be blocked "
                       "if the selected policy or the disclosure ledger cannot permit its output.")
        except Exception:
            st.error("The request could not be completed. Check your OpenAI key, API credits, and access to GPT-4o, then try again.")

st.markdown('''<div class="footer"><span>◈ SAFECOARSEN · SYNTHETIC HR ANALYTICS</span><span>
<a href="https://github.com/mayursk2000/Access_Control_Text2SQL/blob/main/docs/reports/SafeCoarsen_Research_Report.pdf" target="_blank" rel="noopener noreferrer">Research report ↗</a>
&nbsp; / &nbsp; <a href="https://github.com/mayursk2000/Access_Control_Text2SQL" target="_blank" rel="noopener noreferrer">Source code ↗</a>
</span></div>''', unsafe_allow_html=True)
