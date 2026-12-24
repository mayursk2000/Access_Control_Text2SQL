# SafeCoarsen: Privacy-Preserving Text-to-SQL

A LangGraph text-to-SQL agent and Streamlit demo for synthetic HR compensation analytics. SafeCoarsen rewrites aggregate queries using an organizational hierarchy and a disclosure ledger to enforce contributor-count and seniority-diversity policies.

**Authors:** Mayur Kulkarni (msk2277), Prajwal Raghunath (pr2789), Rencong Jiang (rj2798)
**Course:** STAT GR5293, GenAI with LLMs, Spring 2026

## Reports

- [SafeCoarsen research report](docs/reports/SafeCoarsen_Research_Report.pdf) - supplied research PDF, preserved unchanged from [its source](https://github.com/mayursk2000/LLM_based_Gen_AI/blob/main/SafeCoarsen_Research_Report.pdf).
- [Technical report](docs/reports/TECHNICAL_REPORT.pdf) and [Markdown source](docs/reports/TECHNICAL_REPORT.md).
- [Evaluation report](docs/reports/EVALUATION_REPORT.md).
- [Presentation](docs/presentation/SafeCoarsen_Presentation.pptx).

## Repository structure

```text
app.py                       Streamlit entry point
src/safecoarsen/
  agent.py                   LangGraph agent and Text2SQLSession
  rewriter/                  SQL policies, rewriting, coarsening, disclosure ledger
  datasets/                  Synthetic DuckDB database builders
  visualization.py           Evaluation sweep, plotting, and demo helpers
  paths.py                   Repository asset locations
scripts/make_pdf.py           Rebuild the technical report PDF
evaluations/                 Correctness, failure-case, and large-scale harnesses
examples/demo.py             Current interactive CLI demo
examples/legacy/             Earlier demo and agent versions, retained for reference
data/                        Three supplied synthetic DuckDB databases
docs/reports/                Research, technical, and evaluation reports
docs/images/                 Ten evaluation figures
docs/presentation/           Slide deck and extracted presentation text
pyproject.toml               Python package and dependencies
requirements.txt             Editable pip installation entry point
.env.example                 Environment variable template
```

## Install and run

Use Python 3.11 or newer. Run these commands from the repository root:

```sh
git clone https://github.com/mayursk2000/Access_Control_Text2SQL.git
cd Access_Control_Text2SQL
uv sync
uv run streamlit run app.py
```

For pip, create and activate a virtual environment, then run `python -m pip install -r requirements.txt` and `streamlit run app.py`.

The Streamlit app is a single-page privacy playground. Switch between contributor-count (`k`) and seniority-diversity (`l`) policies, adjust the threshold, and see the original and rewritten results update automatically. Policy cards explain what is checked, and a clickable architecture diagram walks through generation, SQL validation, policy rewriting, execution, and release verification. SQL details are collapsed by default. Samples and the plotting pipeline need no API key.

For live questions, visitors enter their own OpenAI API key in the password field. Each request uses that visitor's key with GPT-4o; it never falls back to the host's key. The key is sent to the app server and OpenAI, kept in that visitor's Streamlit session, and is not written to project files. **Forget my key** clears the input. Requests are billed to the visitor's OpenAI account.

The CLI and evaluation harnesses still use `OPENAI_API_KEY` from the environment or the repository's `.env` file.

The package is intended for an editable installation from this research checkout so it can locate the supplied databases and documentation assets. Database paths are resolved relative to the repository. Set `SAFECOARSEN_DATA_DIR` to use a separate directory; it must contain or be populated with the three demo databases.

## Share the demo on Streamlit Community Cloud

In [Streamlit Community Cloud](https://share.streamlit.io/), create an app with:

- Repository: `mayursk2000/Access_Control_Text2SQL`
- Branch: `main`
- Main file: `app.py`
- Python version: `3.13` in Advanced settings

Leave the hosting Secrets editor empty. The demo uses visitor-provided keys for live questions, so the owner does not need to supply a shared API key.

Each visitor gets separate in-memory copies of the synthetic database and private
disclosure ledgers for samples and live questions. Generated SQL is restricted to
department-level aggregate queries, and the demo database cannot access external files.
The deployed app's URL is the link to share with viewers.

## Reproduce the databases and figures

The databases are synthetic and already included. These commands replace them with seeded reproductions:

```sh
uv run python -m safecoarsen.datasets.setup_demo_db
uv run python -m safecoarsen.datasets.setup_complex_db
uv run python -m safecoarsen.datasets.setup_huge_db
uv run python -m safecoarsen.visualization
```

The databases cover 6, 13, and 90 departments respectively. Figures are written to `docs/images/`.

## Evaluations and CLI demo

```sh
uv run python evaluations/eval_harness.py
uv run python evaluations/eval_failure_cases.py
uv run python evaluations/eval_huge.py
uv run python examples/demo.py
```

The current evaluation harnesses require `OPENAI_API_KEY` because they construct an agent session. The correctness harness and interactive CLI can call the model; the failure-case and large-scale harnesses execute SQL directly without model requests. The plotting pipeline also verifies privacy thresholds without constructing an LLM client:

```sh
uv run python -m safecoarsen.visualization
```

The original evaluation report records 537 naive privacy violations repaired with zero remaining violations across its failure-case and large-scale evaluations. See the report for its datasets, thresholds, and limitations; those figures describe the supplied experiment, rather than a general privacy guarantee.

Earlier scripts under `examples/legacy/` are historical implementations and are not the supported demo entry point.

## Rebuild the technical report

```sh
uv sync --extra reports
uv run python scripts/make_pdf.py
```

This renders `docs/reports/TECHNICAL_REPORT.md`, resolves figures from `docs/images/`, and replaces `docs/reports/TECHNICAL_REPORT.pdf`. The separately supplied research PDF is kept unchanged.
