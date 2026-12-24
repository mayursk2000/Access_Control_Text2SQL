"""Sample-first privacy playground with visitor-owned OpenAI keys."""

import pandas as pd
import streamlit as st

from safecoarsen.paths import DATA_DIR
from safecoarsen.playground import DemoEngine, QueryComparison, SAMPLES, generate_sql
from safecoarsen.presentation import architecture_html, stylesheet

st.set_page_config(page_title="SafeCoarsen | Privacy in action", page_icon="◈", layout="wide")
st.markdown(stylesheet(), unsafe_allow_html=True)

QUESTIONS = {
    "Average salary by department": "What is the average salary in each department?",
    "Employee count by department": "How many employees are in each department?",
    "Highest average salaries": "Which departments have the highest average salary?",
}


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


st.markdown('''<div class="product-nav"><div class="wordmark"><span>◈</span> SafeCoarsen</div>
<div class="live-pill">SYNTHETIC DATA · NO KEY NEEDED FOR SAMPLES</div></div>''', unsafe_allow_html=True)
st.title("See what the privacy layer changes.")
st.caption("Small or low-diversity departments are combined into larger groups before sharing an aggregate answer.")

if "sample_engine" not in st.session_state:
    st.session_state.sample_engine = DemoEngine(DATA_DIR / "demo_huge.duckdb")
    st.session_state.live_engine = DemoEngine(DATA_DIR / "demo_huge.duckdb")

question_col, policy_col, threshold_col = st.columns([3, 2, 2], gap="medium")
with question_col:
    sample = st.selectbox("Sample question", list(SAMPLES), format_func=QUESTIONS.get)
with policy_col:
    selection = st.segmented_control("Privacy policy", ["People · k", "Diversity · l"],
                                     default="People · k", key="policy_choice", selection_mode="single")
policy = "diversity" if selection == "Diversity · l" else "contributor"
with threshold_col:
    if policy == "contributor":
        threshold = st.select_slider("Minimum people · k", options=[2, 5, 10, 25, 50, 100, 250], value=25, key="k_threshold")
    else:
        threshold = st.select_slider("Minimum seniority levels · l", options=[1, 2, 3], value=2, key="l_threshold")

rule = f"At least {threshold} distinct people per result." if policy == "contributor" else f"At least {threshold} seniority levels per result (junior, mid, senior)."
st.markdown(f'<div class="active-rule">{rule} <span>Change a control to update the sample.</span></div>', unsafe_allow_html=True)
signature = (sample, policy, threshold)
if st.session_state.get("sample_signature") != signature or "comparison" not in st.session_state:
    try:
        st.session_state.comparison = st.session_state.sample_engine.run(SAMPLES[sample], threshold, policy)
        st.session_state.result_question = QUESTIONS[sample]
        st.session_state.result_source = "Sample"
        st.session_state.sample_signature = signature
    except Exception:
        st.error("No answer could be released. Try another sample or threshold.")


def show_comparison(result: QueryComparison):
    symbol = "k" if result.policy == "contributor" else "l"
    if st.session_state.result_source != "Sample":
        st.subheader(st.session_state.result_question)
    st.markdown(f"**{result.small_groups} groups below policy → {len(result.safe_rows)} released groups** "
                f"· {symbol} ≥ {result.threshold}")
    before, after = st.columns(2, gap="medium")
    for container, safe in ((before, False), (after, True)):
        with container:
            title = "With SafeCoarsen" if safe else "Original answer"
            state = "safe" if safe else ""
            st.markdown(f'<div class="result-heading {state}"><span class="dot"></span>{title}</div>', unsafe_allow_html=True)
            frame = result_frame(result, safe)
            config = {name: st.column_config.NumberColumn(format="$%.2f") for name in frame.columns if "salary" in name.lower()}
            st.dataframe(frame, hide_index=True, height=210, width="stretch", column_config=config)
    with st.expander("See SQL before / after"):
        left, right = st.columns(2)
        left.code(result.sql, language="sql")
        right.code(result.rewritten_sql, language="sql")


if "comparison" in st.session_state:
    show_comparison(st.session_state.comparison)
if st.session_state.pop("live_success", False):
    st.toast("Your answer is shown above.", icon="✅")

st.subheader("Ask your own question")
with st.form("live_question"):
    key_col, ask_col = st.columns([2, 3], gap="medium")
    with key_col:
        visitor_key = st.text_input("Your OpenAI API key", type="password", key="visitor_key", placeholder="sk-…")
    with ask_col:
        question = st.text_input("Your question", placeholder="Ask about department salaries or employee counts", max_chars=1000)
    st.caption("Your key goes to this server and OpenAI, stays in your session, and is not saved to files. API usage is billed to you.")
    submitted = st.form_submit_button("Ask with my key", type="primary")
st.button("Forget my key", on_click=forget_key)

if submitted:
    if not visitor_key.strip() or not question.strip():
        st.warning("Enter your key and a question first.")
    else:
        try:
            with st.spinner("Generating SQL and applying your policy…"):
                sql = generate_sql(question, visitor_key, st.session_state.live_engine)
                result = st.session_state.live_engine.run(sql, threshold, policy)
            st.session_state.comparison = result
            st.session_state.result_question = question
            st.session_state.result_source = "Your question"
            st.session_state.live_success = True
            st.rerun()
        except ValueError:
            st.warning("Ask for department-level salaries or headcounts. The policy or disclosure ledger may also block a query.")
        except Exception:
            st.error("Request failed. Check your key, API credits, and GPT-4o access.")

with st.expander("How the privacy policies work"):
    st.markdown("**People · k:** each result needs at least k distinct employees. Smaller departments roll up to a larger organizational group.\n\n"
                "**Diversity · l:** each result needs at least l distinct seniority levels. A large team with only senior employees can still fail.\n\n"
                "Aggregates are recomputed for the broader group. No statistical noise is added; diversity here refers to seniority, not salary.")
with st.expander("Explore the architecture"):
    st.iframe(architecture_html(policy, threshold), height="content", alt="Interactive SafeCoarsen architecture and policy enforcement flow")

st.markdown('''<div class="footer"><span>◈ SAFECOARSEN · SYNTHETIC HR DATA</span><span>
<a href="https://github.com/mayursk2000/Access_Control_Text2SQL/blob/main/docs/reports/SafeCoarsen_Research_Report.pdf" target="_blank" rel="noopener noreferrer">Report ↗</a>
&nbsp; / &nbsp; <a href="https://github.com/mayursk2000/Access_Control_Text2SQL" target="_blank" rel="noopener noreferrer">Code ↗</a>
</span></div>''', unsafe_allow_html=True)
