"""Single-screen SafeCoarsen demo with visitor-provided OpenAI keys."""

import pandas as pd
import streamlit as st

from safecoarsen.paths import DATA_DIR
from safecoarsen.playground import DemoEngine, QueryComparison, SAMPLES, generate_sql

st.set_page_config(page_title="SafeCoarsen | See the privacy layer", page_icon="🔒", layout="wide")


def forget_key():
    st.session_state.pop("visitor_key", None)


def dataframe(rows, columns, counts):
    frame = pd.DataFrame(rows, columns=columns)
    frame.columns = [str(column).replace("_", " ").capitalize() for column in columns]
    frame.insert(1, "People in group", counts)
    return frame


if "sample_engine" not in st.session_state:
    st.session_state.sample_engine = DemoEngine(DATA_DIR / "demo_huge.duckdb")
    st.session_state.live_engine = DemoEngine(DATA_DIR / "demo_huge.duckdb")

st.title("Ask useful questions. Keep small groups private.")
st.markdown("**SafeCoarsen is a layer between AI-generated SQL and the result you share.** "
            "When a department has too few people, it combines that department with a larger "
            "group in the organization before releasing the answer.")
st.caption("Synthetic HR data · 2,940 employees · 90 departments · A research demo, not a production privacy guarantee")

question_col, policy_col = st.columns([3, 2], gap="large")
with question_col:
    sample = st.selectbox("1. Choose a sample question", list(SAMPLES))
with policy_col:
    threshold = st.select_slider("2. Minimum people in each shared result", options=[2, 5, 10, 25, 50, 100, 250], value=25)
    st.caption("Higher minimum → broader groups, less detail.")

if st.button("Show what the layer changes", type="primary") or "comparison" not in st.session_state:
    try:
        st.session_state.comparison = st.session_state.sample_engine.run(SAMPLES[sample], threshold)
        st.session_state.result_question = sample
        st.session_state.result_source = "Sample SQL · no AI request"
    except Exception:
        st.error("This sample could not be completed. Try another minimum group size.")


def show_comparison(result: QueryComparison):
    st.subheader(st.session_state.result_question)
    st.caption(f"{st.session_state.result_source} · Minimum group size: {result.threshold}")
    st.markdown(f"**{result.small_groups} small groups in the original answer.** "
                f"The layer returns **{len(result.safe_rows)} groups** that each include at least "
                f"**{result.threshold} people**. It changes the grouping, then recomputes the answer.")
    before, after = st.columns(2, gap="large")
    with before:
        st.markdown("#### Without the layer")
        st.caption("Small departments can reveal information about very few people.")
        frame = dataframe(result.raw_rows, result.columns, result.raw_counts)
        frame["Below minimum?"] = ["Yes" if count < result.threshold else "No" for count in result.raw_counts]
        st.dataframe(frame, hide_index=True, height=235, width="stretch")
    with after:
        st.markdown("#### With SafeCoarsen")
        st.caption("Departments are rolled into larger organizational groups when needed.")
        st.dataframe(dataframe(result.safe_rows, result.columns, result.safe_counts), hide_index=True, height=235, width="stretch")
    with st.expander("See the SQL before and after"):
        raw, rewritten = st.columns(2)
        raw.code(result.sql, language="sql")
        rewritten.code(result.rewritten_sql, language="sql")


if "comparison" in st.session_state:
    show_comparison(st.session_state.comparison)

st.divider()
st.subheader("Try your own question")
st.markdown("Bring your OpenAI key to ask about **department salaries or employee counts**. "
            "GPT-4o writes the SQL; the same privacy layer checks and rewrites it.")
with st.form("live_question"):
    key_col, ask_col = st.columns([2, 3])
    with key_col:
        visitor_key = st.text_input("Your OpenAI API key", type="password", key="visitor_key", placeholder="sk-…")
    with ask_col:
        question = st.text_input("Your question", placeholder="Which departments have the highest average salary?", max_chars=1000)
    st.caption("Your key is sent to this app server and OpenAI for your request. It stays in your "
               "session and is not written to files. API usage is billed to your OpenAI account. "
               "The selected minimum group size above applies to your question.")
    submitted = st.form_submit_button("Ask with my key", type="primary")

st.button("Forget my key", on_click=forget_key)
if submitted:
    if not visitor_key.strip() or not question.strip():
        st.warning("Enter your OpenAI key and a question first.")
    else:
        try:
            with st.spinner("Writing SQL, applying the privacy layer, and checking the result…"):
                sql = generate_sql(question, visitor_key, st.session_state.live_engine)
                result = st.session_state.live_engine.run(sql, threshold)
            st.session_state.comparison = result
            st.session_state.result_question = question
            st.session_state.result_source = "Your question · GPT-4o + SafeCoarsen"
            st.rerun()
        except ValueError:
            st.warning("This demo supports department-level salary summaries and employee counts. "
                       "Try a question like ‘What is the average salary in each department?’ "
                       "A sequence of queries can also be blocked by the disclosure ledger.")
        except Exception:
            st.error("The request could not be completed. Check your OpenAI key, API credits, "
                     "and access to GPT-4o, then try again. Your key is not shown in error messages.")

st.caption("Research artifact · All displayed records are synthetic · "
           "[Read the report](https://github.com/mayursk2000/Access_Control_Text2SQL/blob/main/docs/reports/SafeCoarsen_Research_Report.pdf)")
