# Privacy-Preserving Text-to-SQL with SafeCoarsen

A natural-language analytics system for HR compensation data that combines a LangGraph agent (GPT-4o based) with the SafeCoarsen query rewriter. The agent translates natural-language questions to SQL; SafeCoarsen intercepts every generated query and enforces a configurable privacy policy by merging unsafe groups upward through an organisational hierarchy until the policy is satisfied. The agent is privacy-unaware by design — privacy is a property of the rewriter, not the LLM.

**Authors:** Mayur Kulkarni (msk2277), Prajwal Raghunath (pr2789), Rencong Jiang (rj2798)
**Course:** STAT GR5293, GenAI with LLMs, Spring 2026
**Status:** All evaluations passing — 537 / 537 ground-truth privacy leaks repaired across three databases and 30 distinct configurations.

---

## Table of Contents

1. [What this repository contains](#1-what-this-repository-contains)
2. [Quick start](#2-quick-start)
3. [Installation](#3-installation)
4. [Environment setup](#4-environment-setup)
5. [Repository structure](#5-repository-structure)
6. [System architecture](#6-system-architecture)
7. [The three databases](#7-the-three-databases)
8. [Running the Streamlit demo](#8-running-the-streamlit-demo)
9. [Running the evaluations](#9-running-the-evaluations)
10. [Results](#10-results)
11. [Generating plots](#11-generating-plots)
12. [Building the technical PDF](#12-building-the-technical-pdf)
13. [Testing strategy](#13-testing-strategy)
14. [Error handling](#14-error-handling)
15. [Performance characteristics](#15-performance-characteristics)
16. [Troubleshooting](#16-troubleshooting)
17. [Reproducibility checklist](#17-reproducibility-checklist)
18. [Reports and documentation](#18-reports-and-documentation)

---

## 1. What this repository contains

This is a complete, runnable research artifact:

- A **LangGraph agent** that converts natural-language HR analytics questions into DuckDB SQL.
- A **SafeCoarsen query rewriter** that enforces k-anonymity-style and l-diversity-style privacy predicates by walking an organisational hierarchy.
- Three **synthetic HR databases** of increasing size (6, 13, and 90 departments) with deliberately-engineered privacy edge cases.
- Three **independent evaluation harnesses** that verify correctness invariants, contrast naive vs safe behaviour, and sweep across 10 threshold configurations.
- A **plotting pipeline** producing 10 publication-grade PNGs that visualise every result.
- A **Streamlit frontend** structured as a five-step wizard (Setup → Failure → System → Fix → Try It Yourself).
- A **39-page technical PDF report** with everything needed to write a paper from this work.
- A **PowerPoint presentation** covering problem statement, methodology, and evaluation.

Headline numbers across all evaluations:

| Evaluation | Database | Departments | Employees | Configurations | Naive leaks | Safe violations | Repair rate |
|---|---|---:|---:|---:|---:|---:|---:|
| Eval 1 — Correctness Invariants | demo.duckdb | 6 | 97 | 16 invariants | n/a | 0 | — |
| Eval 2 — Failure-Case Contrast | demo_complex.duckdb | 13 | 144 | 4 scenarios | 38 | 0 | 100% |
| Eval 3 — Large-Scale Sweep | demo_huge.duckdb | 90 | 2,940 | 10 sweep points | 499 | 0 | 100% |
| **Total** | | | | **30** | **537** | **0** | **100%** |

---

## 2. Quick start

If you already have the repository cloned, a Python 3.10+ virtual environment with dependencies installed, and an `OPENAI_API_KEY` in `.env`, the fastest path to a working demo is:

```powershell
# Build all three test databases (one-time)
uv run python setup_demo_db.py
uv run python setup_complex_db.py
uv run python setup_huge_db.py

# Run all three evaluations
uv run python eval_harness.py
uv run python eval_failure_cases.py
uv run python eval_huge.py

# Regenerate plots
uv run python make_plots.py

# Launch the Streamlit demo
uv run streamlit run app.py
```

Each command produces a clearly-formatted summary on the console. Nothing is interactive, nothing requires manual confirmation, all artifacts are written to known paths.

If `uv` is not installed, replace `uv run python` with `..\.venv\Scripts\python.exe` (Windows PowerShell) or `../.venv/bin/python` (POSIX) to invoke the project's virtual environment directly.

---

## 3. Installation

### 3.1 Prerequisites

- **Python:** 3.10 or newer (we test on 3.10).
- **OpenAI API key:** required for the LLM agent (used by `eval_harness.py`'s LLM-driven tests, the end-to-end smoke test, and the Streamlit demo's "Try It Yourself" tab). Not required to run `eval_failure_cases.py`, `eval_huge.py`, or `make_plots.py` — those bypass the LLM by going directly through the rewriter.
- **uv** (recommended) or any Python virtual-environment tool. We test with `uv` on Windows 11.

### 3.2 Cloning and dependencies

```powershell
git clone <repository-url> safecoarsen
cd safecoarsen
uv sync
```

`uv sync` reads `pyproject.toml` and installs:

- `duckdb` — embedded analytical database used as the backend.
- `langchain-openai`, `langgraph` — agent stack.
- `sqlglot` — SQL parser used by the rewriter.
- `streamlit` — frontend framework.
- `pandas`, `numpy` — data wrangling.
- `matplotlib` — plotting.
- `python-dotenv` — `.env` loader.
- `markdown-pdf` — converts the technical report to PDF.
- `python-pptx` — used to read the slide deck for tooling.

If you prefer plain pip:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

(A `requirements.txt` is provided alongside `pyproject.toml` for compatibility.)

### 3.3 Verifying the install

After dependencies are installed, run a one-line sanity check:

```powershell
uv run python -c "import duckdb, langchain_openai, langgraph, streamlit, sqlglot, matplotlib; print('OK')"
```

If this prints `OK` you are set. If any import fails, see [Troubleshooting](#16-troubleshooting).

---

## 4. Environment setup

### 4.1 The `.env` file

Create a `.env` file in the repository root containing your OpenAI key:

```
OPENAI_API_KEY=sk-...
```

The system reads this file via `python-dotenv` at startup. Three components depend on it:

- `eval_harness.py` (Eval 1, for the 7 LLM-driven invariants).
- The end-to-end smoke test inside Eval 1.
- `app.py` step 5 (the "Try It Yourself" free-chat tab).

Components that **do not** need the key:

- `eval_failure_cases.py`
- `eval_huge.py`
- `make_plots.py`
- `app.py` steps 1–4

This deliberate separation means you can run the privacy evaluation suite with no API calls and zero LLM cost.

### 4.2 OpenAI model

The agent uses `gpt-4o` at `temperature=0` (configured in `text2sql_agent_v2.py:351`). If you want to switch models, edit `Text2SQLSession.__init__`. The privacy guarantees are independent of model choice.

### 4.3 No system dependencies required

The system runs entirely inside the Python virtual environment. There are no native binaries to install, no GTK libraries (we deliberately use `markdown-pdf` over `weasyprint` for this reason), no C extensions to compile. DuckDB ships as a wheel.

---

## 5. Repository structure

Files are organised by role, not chronology, to keep the codebase navigable:

```
Scale-Ai-Demo - frontend/
|
|-- text2sql_agent_v2.py          # LangGraph agent + Text2SQLSession
|-- sql_rewriter_v2/              # SafeCoarsen rewriter (private dependency)
|   |-- rewriter.py               # Core: SQLRewriter, transform_query
|   |-- policy.py                 # DFC policy DSL parser
|   |-- safe_coarsen.py           # Coarsening algorithm
|   |-- disclose_ledger.py        # Per-session monotone disclosure
|   |-- sqlglot_utils.py          # SQL AST helpers
|   `-- __init__.py               # Public API surface
|
|-- setup_demo_db.py              # Builds demo.duckdb        (6 depts, 97 employees)
|-- setup_complex_db.py           # Builds demo_complex.duckdb (13 depts, 144 employees)
|-- setup_huge_db.py              # Builds demo_huge.duckdb    (90 depts, 2,940 employees)
|
|-- eval_harness.py               # Eval 1 — 16 correctness invariants (LLM + LLM-free)
|-- eval_failure_cases.py         # Eval 2 — 4 naive-vs-safe scenarios
|-- eval_huge.py                  # Eval 3 — 10-point sweep with detailed views
|
|-- make_plots.py                 # Regenerates all PNGs in images/
|-- make_pdf.py                   # Renders TECHNICAL_REPORT.md to PDF
|
|-- app.py                        # Streamlit 5-step wizard
|
|-- images/                       # 10 PNGs from make_plots.py
|-- presentation/
|   `-- SafeCoarsen_Presentation.pptx  # 26-slide deck
|
|-- TECHNICAL_REPORT.md           # 39-page detailed reference (markdown source)
|-- TECHNICAL_REPORT.pdf          # Rendered PDF of the above
|-- EVALUATION_REPORT.md          # Stakeholder-facing evaluation summary
|-- README.md                     # This file
|
|-- demo.duckdb                   # Built by setup_demo_db.py
|-- demo_complex.duckdb           # Built by setup_complex_db.py
|-- demo_huge.duckdb              # Built by setup_huge_db.py
|
|-- pyproject.toml                # Dependencies + project metadata
|-- .env                          # OPENAI_API_KEY (not committed)
`-- README.md
```

The codebase is deliberately flat at the top level. The only nested package is `sql_rewriter_v2/`, which is treated as a third-party library (we use its public API but do not modify it).

### 5.1 Code-organisation principles

- **One responsibility per file.** Each setup_*.py builds exactly one database. Each eval_*.py runs exactly one harness. `make_plots.py` does plotting, `make_pdf.py` does PDF rendering. There are no god-files.
- **Shared helpers live in the file that owns them.** `make_plots.py` exposes `open_session`, `build_descendants`, `swap_policy`, `set_thresholds`, `label_count`, `label_seniority`, `filter_suppressed`, and `classify_label`. `app.py` imports from `make_plots.py` rather than duplicating that logic.
- **No circular imports.** The dependency graph is a DAG: `text2sql_agent_v2.py` and `sql_rewriter_v2/` are leaves; `setup_*.py` and `make_plots.py` depend on them; `eval_*.py` and `app.py` depend on `make_plots.py` and the agent.
- **Type hints throughout.** Function signatures use `from __future__ import annotations` and PEP 604 union syntax (`int | None`).
- **Black-friendly formatting.** Line length 100, double-quoted strings, trailing commas in multi-line calls.

---

## 6. System architecture

```
                                         schema introspection
                                             |
                                             v
   user --question--> LangGraph agent -- SQL --> SafeCoarsen -- rewritten SQL --> DuckDB
                          |              |             |                              |
                          |              |             v                              |
                          |              |     dept_hierarchy                         |
                          |              |     disclosure ledger                      |
                          |              |     policy + predicate                     |
                          |              |                                            |
                          v              <----------- filtered rows -------------------
                    format response
                          |
                          v
                       output
```

The pipeline has three components:

1. **LangGraph agent** — three nodes (`generate_sql`, `execute_sql`, `format_response`) with one conditional edge that short-circuits non-analytical questions. Implemented in [text2sql_agent_v2.py](text2sql_agent_v2.py).
2. **SafeCoarsen rewriter** — takes the SQL the agent emits, parses it with sqlglot, and produces an executable rewritten SQL string that enforces the active policy. Implemented in [sql_rewriter_v2/](sql_rewriter_v2/).
3. **DuckDB backend** — in-process columnar database holding `compensation`, `dept_hierarchy`, and `users` tables.

The full design rationale, predicate-family code listings, the DFC policy DSL, the disclosure ledger semantics, and the coarsening algorithm are documented in [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) sections 4 through 7.

---

## 7. The three databases

We use three databases of increasing complexity, each driving a different evaluation. All three share the same schema:

```sql
CREATE TABLE compensation (
    employee_id VARCHAR,         -- unique per employee
    department  VARCHAR,         -- leaf department name
    salary      DECIMAL(12, 2),  -- annual USD
    seniority   VARCHAR          -- 'junior' | 'mid' | 'senior'
);

CREATE TABLE dept_hierarchy (
    node    VARCHAR,             -- node name
    parent  VARCHAR              -- parent node, or NULL for the root
);

CREATE TABLE users (
    k_threshold INTEGER,         -- contributor threshold for current role
    d_threshold INTEGER          -- diversity threshold for current policy
);
```

Seniority is derived from salary using fixed bands: junior < $130k, mid $130k–$155k, senior >= $155k.

| Database | Depts | Groups | Divisions | Employees | Singletons | Mono-seniority |
|---|---:|---:|---:|---:|---:|---:|
| demo.duckdb | 6 | — | 2 | 97 | 0 | varies |
| demo_complex.duckdb | 13 | — | 4 | 144 | 2 | 9 |
| demo_huge.duckdb | 90 | 27 | 8 | 2,940 | 4 | 57 |

Each `setup_*.py` script:

- Drops any existing `.duckdb` file.
- Recreates the schema.
- Seeds the hierarchy from a hardcoded edge list.
- Generates synthetic employees with `random.Random(seed)` and a fixed seed (42 / 17 / 91 respectively), so results are bit-reproducible.
- Prints a verification summary showing department counts, sizes, and mono-seniority departments.

Build all three:

```powershell
uv run python setup_demo_db.py
uv run python setup_complex_db.py
uv run python setup_huge_db.py
```

---

## 8. Running the Streamlit demo

The Streamlit app is a five-step wizard designed for a live demo audience.

```powershell
uv run streamlit run app.py
```

This opens `http://localhost:8501` in your default browser. The five steps:

1. **Setup** — Hero metrics (90 depts, 2,940 employees, 4 singletons, 57 mono-seniority), the canonical query, the singleton-leak teaser, dept-size visualisation.
2. **The Failure** — Naive SQL output as a colour-coded dataframe; leak rows shown in red, safe rows in green; worst-offender callout names the exposed singleton with its salary. Live-driven by the sidebar policy controls.
3. **The System** — Pipeline diagram, contributor vs diversity explanation, side-by-side original SQL vs rewritten SQL.
4. **The Fix** — Side-by-side dataframes (naive red/green vs safe coloured by hierarchy level); 4 headline metrics (leaks before/after, utility %, rows merged); embedded sweep plots.
5. **Try It Yourself** — Real LLM agent: pick role and predicate, ask any natural-language question, see SQL → rewritten SQL → safe results.

The sidebar contains persistent privacy controls (predicate radio + threshold slider) that drive every step live. Moving the slider on step 2 or step 4 immediately recomputes the dataframes and metrics — no "Run" button required.

### 8.1 Custom port

```powershell
uv run streamlit run app.py --server.port 8765
```

### 8.2 Headless / for screenshots

```powershell
uv run streamlit run app.py --server.headless true
```

### 8.3 Hot-reload during development

Streamlit auto-reloads on file save by default. To opt out, pass `--server.runOnSave false`.

---

## 9. Running the evaluations

Each evaluation is a single Python script with no command-line arguments. Run them in order or independently — they are mutually independent and write no shared state.

### 9.1 Eval 1 — Correctness Invariants

```powershell
uv run python eval_harness.py
```

Runtime: ~30 seconds (dominated by ~7 GPT-4o calls). Output: a per-suite pass/fail breakdown, total `Overall: 16/16 passed`. The 16 invariants and their interpretations are documented in [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) sections 9 and 10.

### 9.2 Eval 2 — Failure-Case Contrast

```powershell
uv run python eval_failure_cases.py
```

Runtime: ~5 seconds (no LLM). For each of 4 scenarios (`k>=5`, `k>=10`, `d>=2`, `d>=3`) it prints the naive SQL output (each row marked LEAK or ok against ground truth), then the SafeCoarsen output, then a verdict line. Final summary: `Across all cases: 38 naive leaks -> 0 after SafeCoarsen`.

### 9.3 Eval 3 — Large-Scale Sweep

```powershell
uv run python eval_huge.py
```

Runtime: ~8 seconds (no LLM). Sweeps over 7 contributor thresholds and 3 diversity thresholds. Output: a 10-row summary table, three detailed views (`k>=25`, `k>=100`, `d>=2`), and a final aggregate `Total naive leaks: 499  Total safe leaks: 0  Repaired: 499/499`.

### 9.4 Running all three sequentially

```powershell
uv run python eval_harness.py; uv run python eval_failure_cases.py; uv run python eval_huge.py
```

(Note: PowerShell's `;` always runs the next command. To run only on success, use `if ($?) { ... }`.)

---

## 10. Results

All three evaluations pass. Headline numbers:

| Evaluation | Pass criterion | Result |
|---|---|---|
| Eval 1 | 16 invariants pass | **16 / 16** |
| Eval 2 | All naive leaks repaired | **38 / 38** |
| Eval 3 | All naive leaks repaired | **499 / 499** |

Eval 3 sweep table:

| Predicate | Threshold | Naive leaks | Safe violations | Repaired | Utility | Latency |
|---|---|---:|---:|---:|---:|---:|
| contributor | k >= 2 | 4 | 0 | 4 / 4 | 96% | 54 ms |
| contributor | k >= 5 | 13 | 0 | 13 / 13 | 86% | 49 ms |
| contributor | k >= 10 | 33 | 0 | 33 / 33 | 73% | 80 ms |
| contributor | k >= 25 | 61 | 0 | 61 / 61 | 46% | 47 ms |
| contributor | k >= 50 | 76 | 0 | 76 / 76 | 28% | 41 ms |
| contributor | k >= 100 | 80 | 0 | 80 / 80 | 20% | 40 ms |
| contributor | k >= 250 | 88 | 0 | 88 / 88 | 7% | 43 ms |
| diversity | d >= 1 | 0 | 0 | — | 100% | 177 ms |
| diversity | d >= 2 | 57 | 0 | 57 / 57 | 38% | 31 ms |
| diversity | d >= 3 | 87 | 0 | 87 / 87 | 8% | 35 ms |

**Median rewrite latency: 47 ms** across all 10 sweep points.

Detailed analysis with full row-level breakdowns, hierarchy-level distributions, and per-case interpretations is in [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) sections 10 through 12, and in [EVALUATION_REPORT.md](EVALUATION_REPORT.md).

---

## 11. Generating plots

```powershell
uv run python make_plots.py
```

Produces 10 PNG files in `images/`:

| File | Shows |
|---|---|
| `01_leaks_vs_safecoarsen.png` | Naive (red) vs SafeCoarsen (green) bars across all 10 configs |
| `02_utility_curve.png` | Utility decay across the contributor / diversity sweeps |
| `03_rollup_distribution.png` | Stacked bars: dept / group / division / root output counts per config |
| `04_dept_size_distribution.png` | Histogram of the 90 dept sizes |
| `05_dept_sizes_with_thresholds.png` | Sorted dept sizes overlaid with all 7 contributor thresholds |
| `06_privacy_utility_frontier.png` | Tradeoff scatter — utility % vs leaks repaired |
| `07_rewrite_latency.png` | Per-query rewriter latency |
| `08_leak_heatmap.png` | Per-department × per-threshold leak status |
| `09_summary_dashboard.png` | Four-panel headline dashboard |
| `10_seniority_breakdown.png` | Departments grouped by seniority diversity (d=1 / d=2 / d=3) |

The script bypasses the LLM entirely — it builds the rewriter directly using the helper functions in `text2sql_agent_v2.py` and runs the same sweep as `eval_huge.py`. Runtime: ~10 seconds.

The plots are pre-rendered into both `EVALUATION_REPORT.md` and `TECHNICAL_REPORT.md`, and embedded in the Streamlit app's step 4. If you regenerate them, all three reports update automatically.

---

## 12. Building the technical PDF

```powershell
uv run python make_pdf.py
```

Converts [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) (39 pages of source markdown) to [TECHNICAL_REPORT.pdf](TECHNICAL_REPORT.pdf). Uses `markdown-pdf`, a pure-Python converter — no system dependencies, no GTK libraries, no Pandoc binary required.

The output PDF includes:

- A linked table of contents
- Branded blue heading hierarchy
- Syntax-highlighted code blocks with line wrapping
- Embedded plots from `images/`
- 0.85"×0.7" Letter-size margins

Runtime: ~15 seconds for a 39-page document. Output: `TECHNICAL_REPORT.pdf`, ~1.5 MB.

---

## 13. Testing strategy

Testing is layered to match the architecture: unit-level tests for invariants, integration tests for the full pipeline, regression tests via the sweep.

### 13.1 Unit-level invariant tests (eval_harness.py)

The 16 invariants in Eval 1 are organised into 7 suites:

| Suite | Tests | LLM | What it verifies |
|---|---:|---|---|
| `sql_generation` | 5 | yes | LLM emits SQL for analytical Q's, NOT_ANALYTICAL otherwise |
| `not_analytical_routing` | 1 | yes | Graph short-circuits — rewriter never called |
| `privacy/contributor` | 3 | no | Every output row's leaf-subtree has count >= k |
| `privacy/diversity` | 3 | no | Every output row's leaf-subtree has seniority >= d |
| `role_monotonicity` | 2 | no | `\|VP\| >= \|associate\| >= \|intern\|`; outputs differ |
| `predicate_differentiation` | 1 | no | Same role + SQL gives different label sets per predicate |
| `end_to_end_smoke` | 1 | yes | Full LLM-to-output pipeline returns rows |

The privacy / monotonicity / differentiation suites bypass the LLM via `rewriter.transform_query()` directly. This isolates the rewriter's behaviour from LLM nondeterminism, makes the tests deterministic, and keeps the harness inexpensive (~7 LLM calls per run).

### 13.2 Ground-truth verification

A central methodological choice: the harness does not trust the rewriter's internal bookkeeping. For every safe-output row:

1. Take the row's label `L`.
2. Walk `dept_hierarchy` to find `leaves(L)` — the set of leaf departments in `L`'s subtree.
3. Issue a fresh DuckDB query against the raw `compensation` table:

```sql
SELECT COUNT(DISTINCT employee_id) FROM compensation
WHERE department IN (<leaves of L>);
```

4. Compare the result against the threshold.

If any row in the safe output fails this independent check, the test fails. This means every "0 violations" we report is verified externally, not asserted by the rewriter itself.

### 13.3 Integration tests (eval_failure_cases.py, eval_huge.py)

Eval 2 and Eval 3 are integration tests that exercise the full rewriter against realistic SQL on realistic-sized data. Eval 2 uses 4 hand-picked scenarios; Eval 3 sweeps 10 threshold configurations.

Both use the same independent ground-truth verification approach as Eval 1's privacy suite. Both write zero state — they are pure read-only against the database (apart from the `users` table, which is reset per case).

### 13.4 End-to-end test (eval_harness.py end_to_end_smoke)

The single end-to-end test in Eval 1 invokes the full LangGraph pipeline:

```python
state = {"question": "What is the average salary in each department?", ...}
final = session.graph.invoke(state)
assert final["sql"] != ""
assert final["rewritten_sql"] != ""
assert len(filter_suppressed(final["results"])) > 0
assert final["error"] is None
```

This is the only test that exercises the LLM end-to-end as a black box. The privacy claim is independently verified by the LLM-free privacy suite.

### 13.5 Frontend smoke test

Running `streamlit run app.py` and navigating through the 5 steps is the manual smoke test for the frontend. The app boots in ~2 seconds, every step renders without errors, and all controls drive the dataframes correctly.

---

## 14. Error handling

Errors surface at three layers: SQL generation, rewriter, and DB execution. Each is handled deterministically.

### 14.1 LLM errors

**Off-topic questions.** The LLM returns the literal string `NOT_ANALYTICAL` per its system prompt. The agent's `route_after_generate` conditional edge skips the rewriter and routes directly to format_response, which prints "I'm an HR analytics assistant. Ask me about salaries, headcounts, or department data." See `text2sql_agent_v2.py:189`.

**Markdown-fenced output.** The LLM occasionally wraps SQL in triple backticks. The `generate_sql` node strips fences before returning. See `text2sql_agent_v2.py:183-188`.

**LLM API failure.** Unhandled by design — if the OpenAI API is unreachable, the langchain client raises and propagates up. The Streamlit app's step 5 catches this and surfaces a user-friendly error.

### 14.2 Rewriter errors

**KILL on every row.** When the disclosure ledger or policy results in every group being suppressed, the rewriter raises an exception containing the substring `KILLing`. The execute_sql node catches this and propagates as `state.error`; the format step renders it as "(blocked by disclosure ledger — all groups suppressed)". See `text2sql_agent_v2.py:208`.

**Malformed input SQL.** sqlglot's parser raises `ParseError`. Caught by execute_sql, surfaced as a regular SQL error.

**Suppressed rows.** Individual rows that fail the policy are emitted with the sentinel `__suppressed__`. The format step (and `filter_suppressed` helper used by every harness) drops these before display.

### 14.3 DuckDB errors

**Catalog conflicts.** The rewriter registers a `kill` UDF on its connection. When two DuckDB connections to the same file try to both register it, DuckDB throws `_duckdb.CatalogException`. The Streamlit app's `_bootstrap()` ensures only one connection exists per session (see `app.py:75`).

**Missing database.** Each setup_*.py and eval_*.py script checks `os.path.exists(DB_PATH)` at startup and prints a clear error message ("Run setup_*.py first") if the database is missing.

**SQL errors.** DuckDB's `_duckdb.ParserException`, `BinderException`, etc. propagate up from `conn.execute()`. The agent catches them in execute_sql; the harnesses report them per case rather than aborting.

### 14.4 Configuration errors

**Missing OPENAI_API_KEY.** `eval_harness.py` and `app.py` (step 5) check at startup and print a clear "Set OPENAI_API_KEY in .env" message. `eval_failure_cases.py`, `eval_huge.py`, and `make_plots.py` do not need the key — they fall back to opening the rewriter directly.

**Missing images/.** `make_pdf.py` warns but proceeds; the PDF will render with broken-image placeholders.

**Missing markdown source.** `make_pdf.py` errors out with a clear message.

### 14.5 No silent failures

The system has zero `except: pass` patterns. Every caught exception is either re-raised, logged, or transformed into a user-visible error message. The few places `except Exception as e` appears, the exception is captured into `state["error"]` so the agent can surface it.

---

## 15. Performance characteristics

### 15.1 Rewriter latency

Across the 10-point sweep on `demo_huge.duckdb` (90 departments, 2,940 employees, 4-level hierarchy):

- **Range:** 31 ms – 177 ms
- **Median:** 47 ms
- **Slowest:** d >= 1 (177 ms) — rewriter walks every group's validation path but performs no merges
- **Fastest:** d >= 2 (31 ms) — aggressive merging shortens the per-row work

Latency is sub-100 ms for all contributor configurations. For comparison, a single GPT-4o call typically takes 500–2,000 ms — the rewriter is nowhere near the system bottleneck.

### 15.2 Caching strategy

The Streamlit app uses `@st.cache_resource` on `_bootstrap()` so the DuckDB connection, the SQLRewriter, and the disclosure ledger are constructed exactly once per session. Subsequent reruns (which Streamlit triggers on every interaction) are no-ops. The `@st.cache_data` decorator is used on `get_db_overview()` for the metric cards on step 1.

### 15.3 LLM-free evaluation paths

Eval 2, Eval 3, and the plotting pipeline all bypass the LLM by going directly through the rewriter:

```python
rewritten = rewriter.transform_query(REF_SQL)
rows = rewriter.conn.execute(rewritten).fetchall()
```

This makes the privacy evaluation suite deterministic, reproducible, and free.

### 15.4 DuckDB column-store

DuckDB is a columnar in-process database. The aggregation queries we run (`SELECT department, AVG(salary) ... GROUP BY department`) compile to vectorised loops over compressed columns. On the 2,940-row DB, the underlying query takes single-digit milliseconds.

### 15.5 Plotting

`make_plots.py` runs the full sweep and generates 10 PNGs in ~10 seconds. Each plot is rendered at 140 DPI to keep file sizes under 200 KB while remaining publication-grade.

### 15.6 PDF generation

`make_pdf.py` uses `markdown-pdf` with `optimize=True`. A 39-page report with 8 embedded plots renders in ~15 seconds to a 1.5 MB PDF.

---

## 16. Troubleshooting

### 16.1 `_duckdb.CatalogException: Scalar Function with name "kill" already exists!`

**Cause.** Two DuckDB connections opened to the same file are clashing on the `kill` UDF that the rewriter registers in its constructor.

**Fix.** This was reported and fixed in `app.py` — the app now opens exactly one connection per session via `_bootstrap()` and shares it across all 5 steps. If you see this error in your own code, ensure you only open one DuckDB connection per `Text2SQLSession`.

### 16.2 `ModuleNotFoundError: No module named 'duckdb'` (or any other dependency)

**Cause.** You are not running inside the project's virtual environment.

**Fix.** Either:
- Use `uv run python <script>` instead of bare `python`.
- Or activate the venv first: `..\.venv\Scripts\Activate.ps1` (Windows PowerShell) / `source ../.venv/bin/activate` (bash).

### 16.3 `error: unrecognized subcommand 'streamlit'` from uv

**Cause.** You ran `uv streamlit run app.py` instead of `uv run streamlit run app.py`. `uv` itself does not have a `streamlit` subcommand — `uv run <cmd>` is the verb that executes `<cmd>` inside the project's environment.

**Fix.** `uv run streamlit run app.py` (note the two `run`s — one is uv's, one is streamlit's).

### 16.4 `Error: demo_huge.duckdb not found`

**Cause.** You have not run `setup_huge_db.py` yet.

**Fix.**

```powershell
uv run python setup_huge_db.py
```

The same applies to `demo.duckdb` (`setup_demo_db.py`) and `demo_complex.duckdb` (`setup_complex_db.py`).

### 16.5 `Error: OPENAI_API_KEY not set`

**Cause.** No `.env` file with the key, or the venv is not loading dotenv.

**Fix.** Create `.env` in the repo root with:

```
OPENAI_API_KEY=sk-...
```

If you do not have a key, you can still run `eval_failure_cases.py`, `eval_huge.py`, `make_plots.py`, and steps 1–4 of the Streamlit app — none of them require the LLM.

### 16.6 Streamlit app shows blank dataframes / missing plots

**Cause.** Either the database is missing or the `images/` folder has not been populated by `make_plots.py`.

**Fix.**

```powershell
uv run python setup_huge_db.py
uv run python make_plots.py
```

Then refresh the browser tab.

### 16.7 `Port 8501 is not available` from Streamlit

**Cause.** Another Streamlit instance is already running.

**Fix.** Either pick a different port (`--server.port 8765`) or stop the previous process. On Windows:

```powershell
Get-NetTCPConnection -LocalPort 8501 | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }
```

### 16.8 PDF rendering produces a much smaller PDF than expected

**Cause.** `make_pdf.py` could not find `images/` and rendered the markdown without embedded plots.

**Fix.** Run `make_plots.py` first to populate `images/`, then re-run `make_pdf.py`.

### 16.9 GPT-4o sometimes returns slightly different SQL between runs

**Expected behaviour.** Even at `temperature=0`, OpenAI's model serving has some non-determinism. This is why the privacy invariant tests bypass the LLM — they are deterministic. The 5 SQL-generation tests in Eval 1 are robust to phrasing differences (they only check whether the response is SQL or `NOT_ANALYTICAL`).

### 16.10 `make_pdf.py` raises a Unicode encoding error

**Cause.** Running on Windows in a console with `cp1252` encoding while the markdown contains characters like the multiplication sign `×` or the greater-than-or-equal `≥`.

**Fix.** The script writes UTF-8 output regardless of console encoding, so this only affects the script's own debug prints (if any). If it fails, set `PYTHONIOENCODING=utf-8` before running:

```powershell
$env:PYTHONIOENCODING="utf-8"; uv run python make_pdf.py
```

---

## 17. Reproducibility checklist

Every result reported in this repository is reproducible from a clean clone. The recipe:

```powershell
# 1. Clone and install
git clone <repository-url> safecoarsen
cd safecoarsen
uv sync

# 2. Configure
echo "OPENAI_API_KEY=sk-..." > .env

# 3. Build all three databases
uv run python setup_demo_db.py
uv run python setup_complex_db.py
uv run python setup_huge_db.py

# 4. Run all three evaluations
uv run python eval_harness.py        # 16 / 16 invariants
uv run python eval_failure_cases.py  # 38 / 38 leaks repaired
uv run python eval_huge.py           # 499 / 499 leaks repaired

# 5. Regenerate all 10 plots
uv run python make_plots.py

# 6. Rebuild the 39-page PDF
uv run python make_pdf.py

# 7. Launch the demo
uv run streamlit run app.py
```

### 17.1 Determinism guarantees

- **Database seeds are fixed.** `setup_demo_db.py` uses `RANDOM_SEED = 42`, `setup_complex_db.py` uses 17, `setup_huge_db.py` uses 91. The same script always produces a bit-identical `.duckdb` file.
- **LLM-free evaluations are deterministic.** Eval 2, Eval 3, and `make_plots.py` produce the same output on every run.
- **LLM-driven tests have probabilistic but bounded variance.** GPT-4o at `temperature=0` is mostly deterministic, but OpenAI does not guarantee bit-identity. Our tests check for behavioural properties (is the response SQL? is it `NOT_ANALYTICAL`?) rather than exact-match strings, so all 5 SQL-generation tests pass under any reasonable model output.

### 17.2 Configuration captured in code

Every magic number used in evaluation is declared at the top of its file:

- `eval_huge.py`: `CONTRIB_KS = [2, 5, 10, 25, 50, 100, 250]` and `DIVERSITY_DS = [1, 2, 3]`.
- `setup_*.py`: per-department headcounts and salary ranges.
- `text2sql_agent_v2.py`: `ROLE_K = {"vp": 1, "associate": 5, "intern": 10}`.

There are no hidden or environment-dependent parameters.

### 17.3 Expected outputs

Running steps 3 and 4 above should produce these exact summaries:

```
$ uv run python eval_harness.py
...
Overall: 16/16 passed

$ uv run python eval_failure_cases.py
...
Across all cases: 38 naive leaks  ->  0 after SafeCoarsen

$ uv run python eval_huge.py
...
Total naive leaks: 499    Total safe leaks: 0    Repaired: 499/499
```

---

## 18. Reports and documentation

In addition to this README, the repository contains:

| Document | Length | Audience |
|---|---|---|
| [README.md](README.md) | 18 sections | First-time users, course graders |
| [EVALUATION_REPORT.md](EVALUATION_REPORT.md) | ~700 lines | Stakeholder-facing evaluation summary with results tables |
| [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) | ~1,200 lines | Full technical reference — design rationale, predicates, ledger, full results |
| [TECHNICAL_REPORT.pdf](TECHNICAL_REPORT.pdf) | 39 pages | Same as above, rendered with embedded plots and TOC |
| [presentation/SafeCoarsen_Presentation.pptx](presentation/SafeCoarsen_Presentation.pptx) | 26 slides | Course presentation deck |

The technical report covers everything that did not fit in this README: the threat model, the DFC policy DSL, the disclosure-ledger semantics, the coarsening algorithm in detail, full results for all 30 configurations, ground-truth verification methodology, code listings, and a full glossary.

---

## License and attribution

This work was produced for STAT GR5293 (GenAI with LLMs) at Columbia University, Spring 2026, by Mayur Kulkarni, Prajwal Raghunath, and Rencong Jiang. The SafeCoarsen rewriter (`sql_rewriter_v2/`) is used as a third-party dependency. The agent, evaluation harness, frontend, plots, and reports in this repository are our original contribution.

---

*End of README.*
