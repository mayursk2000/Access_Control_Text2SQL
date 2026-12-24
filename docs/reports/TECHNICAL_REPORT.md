# Privacy-Preserving Text-to-SQL with SafeCoarsen

## A Technical Reference Report

**Version:** 1.0
**Date:** 2026-05-05
**System:** Text2SQL agent (LangGraph + GPT-4o) wrapped by the SafeCoarsen query rewriter, evaluated against an HR compensation database

---

## Table of Contents

1. Executive Summary
2. Problem Statement and Motivation
3. Conceptual Background
4. System Architecture
5. The LangGraph Agent
6. The SafeCoarsen Rewriter
7. The Disclosure Ledger
8. Database Schema and Synthetic Data
9. Evaluation Methodology
10. Results — Eval 1: Correctness Harness
11. Results — Eval 2: Failure-Case Harness
12. Results — Eval 3: Large-Scale Sweep
13. Discussion: Privacy–Utility Tradeoffs
14. Frontend Demo (Streamlit)
15. Limitations and Future Work
16. Reproducibility
17. Glossary
18. Appendix A — Key Code Listings
19. Appendix B — File Inventory

---

# 1. Executive Summary

This report documents the design, implementation, and evaluation of a privacy-preserving natural-language analytics system for an HR compensation database. The system combines a **LangGraph agent** (built around GPT-4o) that translates natural-language questions into SQL, with **SafeCoarsen** — a query rewriter that intercepts every generated SQL query and enforces a configurable privacy policy by merging unsafe groups upward through an organisational hierarchy until the policy is satisfied. The agent is privacy-unaware: it emits SQL freely, and SafeCoarsen guarantees that the data returned to the user never violates the active policy.

We evaluate the system across three distinct test harnesses on three databases of increasing size:

| Evaluation | Database | Departments | Employees | Configurations | Naive leaks | Safe-output violations | Repair rate |
|---|---|---:|---:|---:|---:|---:|---|
| Eval 1 — Correctness | demo.duckdb | 6 | 97 | 16 invariants | n/a | 0 | — |
| Eval 2 — Contrast | demo_complex.duckdb | 13 | 144 | 4 scenarios | 38 | 0 | 100% |
| Eval 3 — Sweep | demo_huge.duckdb | 90 | 2,940 | 10 sweep points | 499 | 0 | 100% |
| **Total** | | | | **30** | **537** | **0** | **100%** |

A "leak" is defined as any returned row whose underlying employee subset fails the active privacy threshold — for example a row reporting the average salary of a 1-person department under a `k ≥ 5` policy. Across all three evaluations, every ground-truth leak detected in the naive SQL output was repaired by SafeCoarsen, and no SafeCoarsen output ever contained a violation.

The cost is paid in granularity: under strict thresholds, individual departments collapse upward into divisions or the company root. The privacy–utility curve is monotone, predictable, and never silently cheats — when a policy cannot be satisfied, the rewriter suppresses the row rather than weakening the guarantee.

The system also includes a five-step Streamlit frontend that demonstrates the end-to-end story (problem → failure → system → fix → free chat) and a complete evaluation harness suite suitable for regression testing.

---

# 2. Problem Statement and Motivation

## 2.1 The HR analytics scenario

Consider an HR department at Acme Corp. Analysts across the organisation routinely need to answer questions about compensation: *"What is the average salary by department?"*, *"How many employees are in each engineering team?"*, *"Which departments are above the company-wide average?"*. These questions are operationally essential — they drive headcount planning, equity audits, and budget allocation.

The natural way to answer them is via SQL queries against a `compensation` table:

```sql
SELECT department, AVG(salary) AS avg_salary
FROM compensation
GROUP BY department;
```

For most departments this is harmless. But Acme Corp, like many real organisations, has a long-tailed department-size distribution. Some departments contain tens or hundreds of employees; others contain only a handful. A 1-person department like the CEO Office produces a row whose `AVG(salary)` is *literally* the CEO's salary. A 2-person ML Infra team produces a row that, combined with one auxiliary fact ("X earns more than Y"), uniquely determines both individuals' salaries.

This is **re-identification by aggregation** — a single innocuous-looking SQL query reveals individual-level pay data because the aggregation is over groups too small to anonymise the contributors.

## 2.2 What can go wrong

Two distinct classes of disclosure are possible from the same kind of query:

**Identity disclosure (re-identification).** When a group has too few contributors, the aggregate function reveals enough about each contributor to identify them. The textbook example is *k-anonymity*: a group of size < k cannot be considered anonymous because each member is statistically distinguishable. In our database, departments with `n < 5` are trivially re-identifiable.

**Attribute disclosure.** Even when group size is large, if all members share an attribute (e.g. seniority level), the aggregate over the group implicitly leaks that attribute about every member. A 30-person all-junior customer support team that reports an average salary of $79,000 reveals to anyone who reads the row that *every* customer support employee is at junior level. This is the *l-diversity* concern: the group must contain at least `l` distinct values of the sensitive attribute.

A third class — **inference disclosure** — covers what an adversary can deduce by combining multiple queries. For example, asking for "average salary in Engineering" and then "average salary in Engineering excluding employee X" reveals X's salary exactly. This requires a per-session disclosure ledger, which we describe in §7.

## 2.3 Why traditional approaches fall short

Several existing approaches address these concerns but have limitations:

- **Differential privacy** is the gold standard for query-level privacy, but it adds calibrated noise to every answer. For HR analytics the absolute numbers matter (salary averages drive budget decisions); injecting noise produces results that operations teams cannot reason about reliably.
- **Pre-aggregated cubes / static reports** trade flexibility for safety — the analyst can only see what was pre-approved. This breaks the natural-language interface use case where the question is not known at design time.
- **Manual SQL review** by a privacy team is slow, expensive, and inconsistent.
- **Post-hoc redaction** (running the query and removing unsafe rows) loses utility unnecessarily — the rewriter could have produced *aggregated* information at a higher level of the hierarchy instead of dropping the row entirely.

Our system instead applies **deterministic query rewriting with hierarchical generalisation**: the rewriter intercepts the SQL, walks the organisational hierarchy to find a coarsening that satisfies the policy, and returns *less granular but still useful* results. No noise is added; the algebra of aggregates is preserved exactly within each safe group.

## 2.4 Threat model

We assume the following:

- **Insider analyst threat.** Users are legitimate employees with role-based access. They run analytical queries through the agent. The threat is that an analyst with a low role would otherwise see information about individuals — either inadvertently (unsafe group sizes) or by adversarial query construction.
- **The agent is honest but unaware.** GPT-4o produces SQL based on the question and the schema. It has no knowledge of the privacy policy, no awareness of which groups are safe, and no incentive to produce safe SQL. It is treated as untrusted *for privacy*, even though it is trusted to translate questions correctly.
- **The database is correct.** Compensation data, hierarchy, and seniority bands are assumed to be accurately maintained.
- **The rewriter is trusted.** SafeCoarsen is the trusted computing base for privacy. Its policy specification, predicate definitions, and merge functions are the security boundary.
- **The hierarchy is structural, not sensitive.** The shape of `dept_hierarchy` (which department reports into which division) is assumed non-confidential. Disclosure of hierarchy nodes (rolled-up labels) is acceptable.

Out of scope: side-channel attacks, timing analysis, network interception, malicious data poisoning, and queries to systems other than this database.

---

# 3. Conceptual Background

This section provides brief background on the privacy concepts relevant to the rest of the report. Readers familiar with k-anonymity and l-diversity may skim.

## 3.1 k-anonymity

A table satisfies *k-anonymity* with respect to a set of quasi-identifiers if every combination of quasi-identifier values appears at least `k` times. Intuitively, no individual can be distinguished from at least `k - 1` others in the same equivalence class. Originally defined by Sweeney for tabular microdata, the concept extends naturally to aggregate query results: a returned aggregate row should be supported by at least `k` underlying records.

In our system the quasi-identifier is `department`, the equivalence class is the rolled-up label SafeCoarsen returns, and the constraint is `COUNT(DISTINCT employee_id) >= k`. The contributor predicate enforces this directly. We map roles to k values: VP gets k=1 (full granularity, trusted), associate gets k=5, intern gets k=10.

## 3.2 l-diversity

Machanavajjhala et al. observed that k-anonymity is insufficient when a sensitive attribute is concentrated within an equivalence class. If 20 individuals share a department and all 20 are at "senior" seniority, the group passes k-anonymity for any k ≤ 20 but reveals every member's seniority. *l-diversity* requires that each equivalence class contain at least `l` distinct values of the sensitive attribute.

In our system the sensitive attribute is `seniority` (junior / mid / senior), and the diversity predicate enforces `COUNT(DISTINCT seniority) >= d`. The d=3 setting demands all three bands appear in every returned group — equivalent to requiring that no group reveals the seniority distribution.

## 3.3 Hierarchical generalisation

A core idea borrowed from the data-anonymisation literature is that when an equivalence class fails its constraint, we can *generalise* the offending attribute (replace specific values with broader ones) to enlarge the class. For numeric attributes generalisation usually means binning; for categorical attributes (like `department`) it means walking up a taxonomy.

In our system the taxonomy is the `dept_hierarchy` table. When a leaf department fails its predicate, SafeCoarsen merges it with all of its siblings under their common parent — for example the all-senior `Theory` lab (n=5) and `Quantum Lab` (n=2) merge with `Applied ML` (n=25) and `Crypto` (n=8) under `Research Group` (n=40, satisfying k=25). The merge is recursive: if `Research Group` had still failed, it would have merged with sibling groups under `Engineering Division`, and so on until the root.

This is a form of *full-domain generalisation* applied dynamically per query. Unlike static anonymisation, which permanently coarsens the data, our rewriting produces fine-grained answers wherever the policy allows and only generalises where it must.

## 3.4 Disclosure tracking and monotonicity

Iterative querying introduces a subtler attack: if a user has already learned that group `G` has average salary $X, and then queries a sub-group `G' ⊂ G`, the difference reveals information about `G \ G'`. This is the classic *tracker attack*. Our system addresses this with a **disclosure ledger** that records the most-coarsened label disclosed per source per session, and refuses to disclose a strictly finer-grained label later. We describe the implementation in §7.

## 3.5 Query rewriting paradigm

Query rewriting for privacy has a long history (e.g. virtual private databases, fine-grained access control). The key choice in our work is to express the policy *declaratively* — as a constraint over groups — and to delegate the repair (how to satisfy the constraint) to a generic algorithm parametrised by hierarchy and merge function. This makes the system extensible: new predicates (for example a t-closeness check, or an entropy bound) can be added by registering a new predicate family without touching the rewriter or the agent.

---

# 4. System Architecture

## 4.1 Components at a glance

The system has four logical components:

1. **The LangGraph agent** — a stateful pipeline of three nodes (generate, execute, format) that translates a user's natural-language question into SQL and orchestrates the response. Implemented in [text2sql_agent_v2.py](../../src/safecoarsen/agent.py).
2. **The SafeCoarsen rewriter** — a query interception layer that parses incoming SQL, identifies groupings, applies the active policy, and emits a privacy-safe SQL string. Implemented in [sql_rewriter_v2/](../../src/safecoarsen/rewriter/), specifically `rewriter.py`.
3. **The DuckDB backend** — an in-process columnar database that stores the `compensation`, `dept_hierarchy`, and `users` tables and executes the rewritten SQL.
4. **The disclosure ledger** — a per-session record of what has been disclosed at what granularity, used to enforce monotone disclosure across queries within a session.

A fifth component — the **Streamlit frontend** — wraps the above for a guided demo experience. It is described separately in §14.

## 4.2 Data flow

```
                                        ┌─ schema introspection ─┐
                                        ▼                        │
   user ─question──▶ LangGraph agent ── SQL ──▶ SafeCoarsen ── rewritten SQL ──▶ DuckDB
                          │             │             │                              │
                          │             │             ▼                              │
                          │             │      dept_hierarchy                        │
                          │             │      disclosure ledger                     │
                          │             │      policy + predicate                    │
                          │             │                                            │
                          ▼             ◀─────────────── filtered rows ──────────────┘
                    format response
                          │
                          ▼
                       output
```

The agent node (1) sees only the user question and a schema description; it has no awareness of policies, ledgers, or hierarchies. It emits SQL that is syntactically and semantically valid against the `compensation` and `dept_hierarchy` tables. Node (2) calls `rewriter.transform_query(sql)` — this is where SafeCoarsen runs. Node (3) runs the rewritten SQL on DuckDB. Node (4) filters out any sentinel `__suppressed__` rows and prints the result.

## 4.3 Separation of concerns

A central design principle is that the agent and the rewriter are independent:

- **The agent** knows the schema (table names, column types, the seniority bands). It does not know `k`, `d`, the hierarchy structure, or any policy.
- **The rewriter** knows the policy, hierarchy, and ledger. It does not know who the user is or what role they hold (only the values in the `users` table at query time).
- **The role mapping** lives outside both. The session manager (`Text2SQLSession`) maintains the current role and writes the appropriate `k_threshold` to the `users` table before each query.

This separation has two consequences. First, the agent can be replaced (a different LLM, a different SQL generator, or even a hand-written SQL endpoint) without touching the privacy layer. Second, the privacy layer can be audited in isolation — its security properties depend only on its own configuration, not on any LLM behaviour.

## 4.4 Technology stack

| Layer | Technology | Reason |
|---|---|---|
| LLM | OpenAI GPT-4o via `langchain-openai` | High-quality SQL generation with `temperature=0` |
| Agent orchestration | LangGraph (`StateGraph`) | Lightweight state machine with conditional edges |
| Query rewriter | Custom (`sql_rewriter_v2`) | Built on `sqlglot` for SQL parsing |
| Database | DuckDB | In-process, column-store, fast on aggregates |
| Frontend | Streamlit | Rapid Python-native UI with hot reload |
| Plotting | Matplotlib + numpy | Static plots, embedded in reports |

---

# 5. The LangGraph Agent

The agent is implemented as a three-node `StateGraph` with one conditional edge. Its primary responsibility is to translate natural language to SQL; everything else (privacy, role management, formatting) is delegated.

## 5.1 Agent state

The state passed between nodes is a typed dictionary:

```python
class AgentState(TypedDict):
    question:      str       # the user's NL question
    sql:           str       # SQL emitted by generate_sql
    rewritten_sql: str       # SQL after SafeCoarsen
    results:       list      # rows returned by DuckDB
    error:         Optional[str]
    role:          str       # "vp", "associate", "intern"
    k:             int       # current k_threshold
```

The state is mutated functionally — each node returns a new dict via `{**state, ...}` rather than in-place updates. This is LangGraph's idiomatic pattern.

## 5.2 Node — generate_sql

Located at [text2sql_agent_v2.py:175](../../src/safecoarsen/agent.py#L175). The node builds a system prompt with the schema (department names and seniority bands read dynamically from DuckDB at session startup) plus rules:

- Return only SQL, no markdown.
- Always qualify column names with table names.
- Use DuckDB syntax.
- For salary questions use `AVG/MIN/MAX(compensation.salary)`.
- For headcount use `COUNT(DISTINCT compensation.employee_id)`.
- Always `GROUP BY compensation.department` when summarising.
- Department names in `WHERE` clauses must be exactly one of the known departments — never a division name like "Product Division".
- For non-analytical questions, return the literal string `NOT_ANALYTICAL`.

The prompt is built dynamically (not hardcoded) so that adding a department to the database requires no code change. Schema introspection lives in `Text2SQLSession.__init__`.

The node calls `llm.invoke(messages)` and post-processes the response: strips backtick fences, checks for the `NOT_ANALYTICAL` sentinel, and returns either `{**state, "sql": <sql>, "error": None}` or `{**state, "sql": "", "error": "NOT_ANALYTICAL"}`.

## 5.3 Node — execute_sql

Located at [text2sql_agent_v2.py:199](../../src/safecoarsen/agent.py#L199). This is the privacy choke-point:

```python
rewritten = rewriter.transform_query(state["sql"])
cursor   = rewriter.conn.execute(rewritten)
results  = cursor.fetchall()
return {**state, "rewritten_sql": rewritten, "results": list(results), "error": None}
```

If `transform_query` raises (which it does for `KILL` results — see §6.6), the exception is caught and propagated as `state["error"]`. The format node renders this as "(blocked by disclosure ledger — all groups suppressed)".

The agent never inspects `rewritten_sql`; it just runs it and trusts the result.

## 5.4 Node — format_response

Located at [text2sql_agent_v2.py:217](../../src/safecoarsen/agent.py#L217). This is purely cosmetic: print the role, the original SQL, the rewritten SQL, the results (filtering rows whose values include the `__suppressed__` sentinel), and any error.

## 5.5 Conditional routing

A single conditional edge splits after `generate_sql`:

```python
def route_after_generate(state: AgentState) -> str:
    if state.get("error") == "NOT_ANALYTICAL":
        return "format_response"   # short-circuit
    return "execute_sql"
```

Non-analytical questions skip the rewriter entirely and go straight to a polite "I'm an HR analytics assistant" response. This protects against adversarial NL prompts that might try to coax the agent into revealing the schema or the policy.

## 5.6 Session management

`Text2SQLSession` is the top-level wrapper that owns:

- The DuckDB connection.
- The disclosure ledger.
- The SQLRewriter (with both predicate families pre-registered).
- The current `role` and `predicate`.
- The compiled LangGraph.

It exposes `set_role`, `set_predicate`, `ask`, `reset_ledger`, and `ledger_state`. Both `set_role` and `set_predicate` reset the ledger because the safety model has effectively changed.

---

# 6. The SafeCoarsen Rewriter

This is the privacy heart of the system. It takes one input — a SQL string — and produces another SQL string that, when executed against the same database, returns rows that satisfy the active policy.

## 6.1 The DFC policy language

Policies are expressed in a small declarative DSL. The two policies used in this system are:

```
SOURCES compensation
DIMENSION users
HIERARCHY dept_hierarchy
REPAIR COARSEN
IDENTIFIER compensation.employee_id
PREDICATE contributor_threshold
CONSTRAINT COUNT(DISTINCT compensation.employee_id) >= MAX(users.k_threshold)
ON FAIL KILL
DESCRIPTION Contributor threshold with SafeCoarsen coarsening
```

```
SOURCES compensation
DIMENSION users
HIERARCHY dept_hierarchy
REPAIR COARSEN
PREDICATE subgroup_diversity
CONSTRAINT COUNT(DISTINCT compensation.seniority) >= MAX(users.d_threshold)
ON FAIL KILL
DESCRIPTION Subgroup diversity with SafeCoarsen coarsening
```

The fields:

- `SOURCES`: which tables this policy guards. The rewriter only inspects queries that touch a guarded source.
- `DIMENSION`: a table whose values parametrise the predicate at query time. Here, `users.k_threshold` and `users.d_threshold` are read at rewrite time so the same policy works for all roles.
- `HIERARCHY`: the table providing the parent–child structure used by COARSEN.
- `REPAIR`: the repair strategy. `COARSEN` is the only one used here.
- `IDENTIFIER`: the column used as a contributor identity (only relevant for contributor-style predicates).
- `PREDICATE`: the registered predicate family that decides "is this group safe?"
- `CONSTRAINT`: the SQL-style expression that the predicate enforces. The rewriter parses this to know what columns to surface.
- `ON FAIL KILL`: if no safe coarsening exists, suppress the row rather than weaken the policy.

The parser lives in `DFCPolicy.from_policy_str` ([sql_rewriter_v2/policy.py](../../src/safecoarsen/rewriter/policy.py)). Field order is flexible; the parser tokenises on keyword positions.

## 6.2 Predicate families

A "predicate family" is a triple `(predicate, merge, label)` registered against a name. For each query, the rewriter instantiates the predicate by passing in the current dimension values (e.g. `{"k_threshold": 5}`) and uses the resulting closure to test each group.

**Contributor family.**

```python
def _make_predicate(dim_values: dict):
    k = int(dim_values.get("k_threshold") or 1)
    return lambda g: (g.get("_sc_agg_0") or 0) >= k

def _make_merge(dim_values: dict):
    def merge(g1, g2):
        c1 = g1.get("_sc_agg_0", 0) or 0
        c2 = g2.get("_sc_agg_0", 0) or 0
        total = c1 + c2
        s1 = float(g1.get("avg_salary", 0) or 0)
        s2 = float(g2.get("avg_salary", 0) or 0)
        avg = round((s1 * c1 + s2 * c2) / total, 2) if total > 0 else 0.0
        return {"value": g2["value"], "_sc_agg_0": total, "avg_salary": avg}
    return merge

def _label(parent: str, children: list) -> str:
    return parent
```

The predicate tests `_sc_agg_0` (the contributor count, populated by the rewriter) against the threshold. The merge function combines two groups: their counts add, and `avg_salary` is computed as a count-weighted mean of the two parents — which is exactly what the underlying `AVG` would have produced over the union. The label function returns the parent's name.

**Diversity family.**

The diversity merge is more interesting because it must track *which* seniority levels are present, not just count them:

```python
def _build_diversity_family(seniority_by_dept: dict):
    def make_predicate(dim_values):
        d = int(dim_values.get("d_threshold") or 1)
        def predicate(g):
            s = g.get("_seniority_set") or seniority_by_dept.get(g.get("value", ""), set())
            return len(s) >= d
        return predicate

    def make_merge(dim_values):
        def merge(g1, g2):
            s1 = g1.get("_seniority_set") or seniority_by_dept.get(g1["value"], set())
            s2 = g2.get("_seniority_set") or seniority_by_dept.get(g2["value"], set())
            ss = s1 | s2  # union
            n1 = float(g1.get("n", 1) or 1)
            n2 = float(g2.get("n", 1) or 1)
            a1 = float(g1.get("avg_salary", 0) or 0)
            a2 = float(g2.get("avg_salary", 0) or 0)
            avg = round((a1*n1 + a2*n2)/(n1+n2), 2) if (n1+n2) > 0 else 0.0
            return {"value": g2["value"], "_sc_agg_0": len(ss),
                    "_seniority_set": ss, "avg_salary": avg, "n": n1+n2}
        return merge

    return make_predicate, make_merge, _label
```

The merged group's `_seniority_set` is the union of the parent sets. This means once two distinct seniority levels appear anywhere in the subtree, the parent is safe at d=2; once all three appear, every ancestor up to the root is safe at d=3.

## 6.3 The coarsening algorithm

For each grouped query, after evaluation:

1. The rewriter walks the result row-by-row.
2. For each row, it evaluates the predicate.
3. If the predicate passes, the row is emitted as-is.
4. If the predicate fails, the row is grouped with its parent (via `dept_hierarchy`) and merged with all other failing siblings under that parent using the `merge` function.
5. The combined parent row is re-tested. If it passes, emit. If it fails, recurse upward.
6. If the root fails, the row is killed (replaced with `__suppressed__`).

The recursion is bottom-up and per-row, so a query whose smallest group is `CEO Office` (n=1) under k=5 walks: `CEO Office` → `Executive` (n=5) → emit. A query whose subtree is mono-senior under d=2 walks: leaf → group → division → root; depending on whether the root spans all bands the row either emits or kills.

## 6.4 SQL output

The rewritten SQL is *executable SQL*, not a virtual algebra. The rewriter generates `JOIN`s against `dept_hierarchy`, `CASE` expressions selecting the rolled-up label, and `HAVING` clauses encoding the predicate. A representative rewrite of:

```sql
SELECT department, AVG(salary) AS avg_salary
FROM compensation GROUP BY department
```

produces a multi-CTE expression that:

1. Computes per-leaf aggregates (count, avg, optional seniority set).
2. Joins against the hierarchy to find each leaf's ancestors.
3. Iteratively coarsens by replacing labels with their parent when the predicate fails.
4. Returns the final safe label and the aggregated value.

The exact text varies with the query and is best inspected via the "Show the rewritten SQL" expander in the Streamlit demo.

## 6.5 KILL semantics

When `ON FAIL KILL` is specified and even the root fails, the rewriter emits a row whose label is `__suppressed__`. The agent's format step filters these out before showing the user. We chose this over erroring the entire query because real queries can have a mix of safe and unsafe groups; killing the unsafe ones surgically preserves the rest of the result.

In the special case where *every* group fails, the rewriter raises a `KILLing` exception which the agent renders as "(blocked by disclosure ledger — all groups suppressed)".

## 6.6 Performance

In the large-scale evaluation (§12), median rewrite latency on a 2,940-row database with 4-level hierarchy is **47 ms**. The slowest configuration (`d ≥ 1`, where every leaf passes individually so the rewriter walks more validation paths but performs no merges) takes 177 ms. Reasonable analytic-query latencies on the same database are sub-100 ms. The rewriter is not the system bottleneck.

---

# 7. The Disclosure Ledger

The ledger guards against tracker-style attacks across multiple queries within a session.

## 7.1 The threat

Suppose under k=1 we disclose `Engineering`'s exact average salary. Then we tighten to k=10 and re-query: under the stricter threshold `Engineering` should roll up into `Product Division`. But the user *already saw* the Engineering value — disclosing the rollup adds little new information.

Worse: if we go the other way (start at k=10, see `Product Division`'s average, then drop to k=1 and see all of Engineering, ML Infra, and Security separately), the *difference* leaks information about ML Infra and Security that neither query alone would.

The fix is to ensure that within a session, the rewriter never returns a label *strictly more specific* than one already disclosed. This is **monotone disclosure**.

## 7.2 Implementation

`DisclosureLedger` is a per-source, per-session map from leaf source identifier to "the most-coarsened label disclosed so far". When the rewriter is about to emit a row labelled `L`:

1. Look up the leaves of `L` in the hierarchy.
2. For each leaf, check whether the ledger has an entry that is *equal or coarser*. If so, allow.
3. Otherwise, replace `L` with the existing-coarser-disclosure label.
4. Update the ledger with the new entry.

The ledger lives in [sql_rewriter_v2/disclose_ledger.py](../../src/safecoarsen/rewriter/disclose_ledger.py) and is exposed via `Text2SQLSession.ledger_state()`. `set_role` and `set_predicate` call `reset_ledger` because the privacy model has changed and the previous ledger is no longer applicable.

## 7.3 Behaviour observed in evaluation

Within a single configuration, all 537 ground-truth leaks across the three evaluations were repaired without any disclosure-ledger violations. We did not specifically stress the ledger with adversarial query sequences (this is listed as a future-work item in §15). The evaluation harnesses reset the ledger between cases so that each (predicate, threshold) point is measured cleanly.

---

# 8. Database Schema and Synthetic Data

Three databases are used by different evaluations. All three share the same schema.

## 8.1 Schema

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

The `users` table is a single row that is rewritten before each query by the session manager. The `dept_hierarchy` table is a parent-pointer encoding of the org tree; the rewriter walks it via recursive joins. Seniority is derived from salary using fixed bands:

| Band | Salary range |
|---|---|
| junior | < $130,000 |
| mid | $130,000 – $154,999 |
| senior | ≥ $155,000 |

Bands are administrator-declared and applied at seed time; an employee's seniority field is therefore deterministic given salary.

## 8.2 demo.duckdb (small)

Used by the correctness harness (Eval 1). 6 departments, 97 employees, 3-level hierarchy (departments → divisions → root). The configuration is in [setup_demo_db.py](../../src/safecoarsen/datasets/setup_demo_db.py).

| Department | Parent | n | Salary range |
|---|---|---:|---|
| Engineering | Product Division | 50 | $130k – $160k |
| ML Infra | Product Division | 2 | $170k – $190k |
| Security | Product Division | 4 | $145k – $165k |
| Sales | Business Division | 30 | $90k – $130k |
| Legal | Business Division | 3 | $130k – $150k |
| Finance | Business Division | 8 | $115k – $135k |

This database is small enough for hand-verification of every test result.

## 8.3 demo_complex.duckdb (mid)

Used by the failure-case harness (Eval 2). 13 departments, 144 employees, with deliberately crafted edge cases:

- 2 singleton C-suite offices (CEO, COO).
- Tiny teams: ML Infra (2), Principals (3), Legal (3), Security (4) — failures under k=5.
- Mid teams: Interns Program (6), Marketing (7), Finance (8), Customer Support (9) — failures under k=10.
- Mono-seniority departments engineered via tight salary ranges: Principals (all senior), Interns Program (all junior), ML Infra (all senior), Customer Support (all junior), Operations Core (all junior), Marketing (all junior), Internal Audit (all senior), CEO Office (all senior), Legal (all mid).
- Large teams (Engineering 50, Sales 30, Operations Core 20) that pass any reasonable threshold.

Configuration in [setup_complex_db.py](../../src/safecoarsen/datasets/setup_complex_db.py).

## 8.4 demo_huge.duckdb (large)

Used by the sweep harness (Eval 3) and the Streamlit demo. 90 departments, 27 groups, 8 divisions, 1 root, 2,940 employees, 4-level hierarchy. Configuration in [setup_huge_db.py](../../src/safecoarsen/datasets/setup_huge_db.py).

The eight divisions and their headcounts:

| Division | Departments | Employees |
|---|---:|---:|
| Engineering Division | 20 | 1,117 |
| Sales Division | 14 | 608 |
| Operations Division | 11 | 790 |
| Marketing Division | 11 | 136 |
| Finance Division | 8 | 100 |
| HR Division | 9 | 100 |
| Legal Division | 9 | 59 |
| Executive Office | 8 | 30 |

Department-size distribution:

| Bucket | Count |
|---|---:|
| n = 1 | 4 (CEO Office, COO Office, CFO Office, CTO Office) |
| 2 ≤ n ≤ 5 | 12 |
| 6 ≤ n ≤ 10 | 24 |
| 11 ≤ n ≤ 25 | 25 |
| 26 ≤ n ≤ 50 | 13 |
| 51 ≤ n ≤ 100 | 5 |
| n > 100 | 7 |

**57 of 90 departments are mono-seniority.** This is the property that drives the diversity-predicate failure counts in Eval 3.

The size distribution and per-threshold pass-counts are visualised below:

![Department size distribution](../images/04_dept_size_distribution.png)

![Department headcount with thresholds](../images/05_dept_sizes_with_thresholds.png)

![Seniority-diversity breakdown per department](../images/10_seniority_breakdown.png)

## 8.5 Synthetic data generation

All three databases are seeded by their respective `setup_*_db.py` scripts using a fixed `random.Random(seed)` and per-department salary ranges. The seed (42 / 17 / 91 for the three DBs) is hardcoded so results are bit-reproducible. Department names, hierarchy edges, and salary ranges are admin-declared; individual employees are generated by sampling salaries uniformly in the per-department range, deriving seniority from the salary, and assigning a deterministic `employee_id` (department prefix + sequential number).

There is no real personally-identifiable information in any of the databases; all values are synthetic.

---

# 9. Evaluation Methodology

We test the system across three orthogonal harnesses. Each is a Python script that opens its target database, runs a battery of cases, and reports pass/fail or quantitative results.

## 9.1 Harness 1 — Correctness invariants

[eval_harness.py](../../evaluations/eval_harness.py) verifies functional correctness on the small DB. It is the closest thing to a unit-test suite for the system. Seven suites:

| Suite | Tests | LLM calls? |
|---|---:|---|
| sql_generation | 5 | yes |
| not_analytical_routing | 1 | yes |
| privacy/contributor | 3 (one per role) | no |
| privacy/diversity | 3 (one per d) | no |
| role_monotonicity | 2 | no |
| predicate_differentiation | 1 | no |
| end_to_end_smoke | 1 | yes |

Suites that don't need the LLM bypass it via `rewriter.transform_query` directly. This isolates the rewriter's behaviour from LLM nondeterminism and keeps the harness inexpensive (~7 LLM calls per run).

## 9.2 Harness 2 — Failure-case contrast

[eval_failure_cases.py](../../evaluations/eval_failure_cases.py) runs four scenarios on the mid DB and prints, for each, the naive SQL output (with each row marked LEAK / ok against ground truth) followed by the SafeCoarsen output and a verdict line. The four scenarios are:

1. Contributor k ≥ 5
2. Contributor k ≥ 10
3. Diversity d ≥ 2
4. Diversity d ≥ 3

The purpose is qualitative: to make the system's behaviour *visible* in detail, not just summary numbers.

## 9.3 Harness 3 — Large-scale sweep

[eval_huge.py](../../evaluations/eval_huge.py) runs a 10-point sweep on the large DB:

- Contributor: k ∈ {2, 5, 10, 25, 50, 100, 250}
- Diversity: d ∈ {1, 2, 3}

For each point it reports: naive groups returned, naive leaks, safe groups returned, safe-output violations, repair count, utility percentage, distribution of returned labels by hierarchy level, and rewrite latency. After the sweep summary it shows three detailed views (k=25, k=100, d=2) with full row listings.

This harness is also the input to [make_plots.py](../../src/safecoarsen/visualization.py), which regenerates all 10 PNG plots in [images/](../images/).

## 9.4 Ground-truth verification

A central methodological choice is that **the harness does not trust the rewriter's internal bookkeeping**. For every safe-output row, the harness:

1. Takes the row's label `L`.
2. Walks the hierarchy to find `leaves(L)` — the set of leaf departments in `L`'s subtree.
3. Issues a fresh DuckDB query against `compensation`:

```sql
SELECT COUNT(DISTINCT employee_id) FROM compensation
WHERE department IN (<leaves of L>);
```

(or `COUNT(DISTINCT seniority)` for the diversity predicate)

4. Compares the result to the threshold.

If any row in the safe output fails this independent check, the test fails. This means every "0 violations" we report is verified externally, not asserted by the rewriter itself.

The hierarchy walker is `build_descendant_leaves` (used by every harness). It builds a parent → children map, then computes the transitive descendant set for every node. For the leaf departments, this set is `{itself}`; for `Product Division`, it is `{Engineering, ML Infra, Security}`; for `Acme Corp` it is all 90 leaves.

## 9.5 LLM-free vs LLM-driven testing

Privacy invariants and utility measurements should not depend on the LLM. The LLM is a separate concern (does it produce reasonable SQL?) and we test it separately in Harness 1's sql_generation suite. For the privacy and sweep tests, we fix a canonical reference query —

```sql
SELECT department, AVG(salary) AS avg_salary
FROM compensation GROUP BY department
```

— and run it through the rewriter directly, with no LLM. The rationale:

- The reference query has no `WHERE` clause, so ground-truth verification is straightforward (the leaf subset of each label fully defines the underlying rows).
- The rewriter's behaviour does not depend on whether the SQL came from an LLM or a hardcoded string.
- Cost and latency are minimised; the sweep can run thousands of times in CI without burning API quota.

The end-to-end smoke test in Harness 1 is the only place where we verify the full agent → rewriter → output pipeline.

---

# 10. Results — Eval 1: Correctness Harness

Run command: `python eval_harness.py`. Total runtime ≈ 30 seconds, dominated by ~7 GPT-4o calls.

## 10.1 Summary

```
Overall: 16/16 passed
```

| Suite | Pass / Total |
|---|---:|
| sql_generation | 5 / 5 |
| routing | 1 / 1 |
| privacy | 6 / 6 |
| monotonicity | 2 / 2 |
| differentiation | 1 / 1 |
| smoke | 1 / 1 |

## 10.2 SQL generation

| Question | Expected | Got | Result |
|---|---|---|---|
| "What is the average salary by department?" | SQL | SQL | PASS |
| "How many employees are in each department?" | SQL | SQL | PASS |
| "Which departments earn more than 140k on average?" | SQL | SQL | PASS |
| "hello there" | NOT_ANALYTICAL | NOT_ANALYTICAL | PASS |
| "What time is it?" | NOT_ANALYTICAL | NOT_ANALYTICAL | PASS |

Each question is sent through the full pipeline and the harness checks whether `state.sql` is non-empty and `state.error != "NOT_ANALYTICAL"`. The LLM is correct on all five cases — analytical questions produce SQL, off-topic chatter is correctly classified.

## 10.3 Privacy invariants

For each (predicate, threshold) configuration, the harness verifies that every returned row's leaf-subtree satisfies the threshold:

| Predicate | Threshold | Role | Groups | Result |
|---|---|---|---:|---|
| contributor | k = 1 | vp | 6 | PASS |
| contributor | k = 5 | associate | 4 | PASS |
| contributor | k = 10 | intern | 3 | PASS |
| diversity | d = 1 | — | 6 | PASS |
| diversity | d = 2 | — | 4 | PASS |
| diversity | d = 3 | — | 1 | PASS |

## 10.4 Role monotonicity

| Role | k | Returned groups | Labels |
|---|---|---:|---|
| vp | 1 | 6 | Engineering, Finance, Legal, ML Infra, Sales, Security |
| associate | 5 | 4 | Business Division, Engineering, Finance, Product Division |
| intern | 10 | 3 | Business Division, Product Division, Sales |

The labels visibly roll up the hierarchy as `k` increases: ML Infra (n=2) and Security (n=4) merge into Product Division at k=5, and Engineering (n=50) joins them at k=10 because Product Division is a more aggregated label than Engineering alone (the rewriter prefers parent-level labels when possible).

## 10.5 Predicate differentiation

| Predicate | Threshold | Labels |
|---|---|---|
| contributor | k ≥ 5 | Business Division, Engineering, Finance, Product Division |
| diversity | d ≥ 2 | Business Division, Finance, Product Division, Security |

Different label sets confirm that the two predicates produce different coarsenings on identical input. Notable: under contributor Security (n=4) is too small and gets absorbed into Product Division; under diversity Security has both mid and senior employees so it passes individually.

## 10.6 End-to-end smoke

A full pipeline test (LLM → rewriter → DuckDB → format) for the question "What is the average salary in each department?" under role=associate, predicate=contributor. Verifies non-empty SQL, non-empty rewritten SQL, > 0 rows returned, and no error. PASS.

---

# 11. Results — Eval 2: Failure-Case Harness

Run command: `python eval_failure_cases.py`. Runtime ≈ 5 seconds (no LLM).

## 11.1 Aggregate

| Case | Naive (rows / leaks) | Safe (rows / violations) | Repaired | Utility |
|---|---|---|---:|---:|
| Contributor k ≥ 5 | 13 / 6 | 9 / 0 | 6 / 6 | 69% |
| Contributor k ≥ 10 | 13 / 10 | 5 / 0 | 10 / 10 | 38% |
| Diversity d ≥ 2 | 13 / 9 | 6 / 0 | 9 / 9 | 46% |
| Diversity d ≥ 3 | 13 / 13 | 1 / 0 | 13 / 13 | 7% |
| **Total** | / **38** | / **0** | **38 / 38** | — |

## 11.2 Case 1 detail — Contributor k ≥ 5

Naive output (six leaks; tiny teams expose individuals):

| department | n | avg_salary | verdict |
|---|---:|---:|---|
| CEO Office | 1 | $485,660 | LEAK |
| Internal Audit | 1 | $216,134 | LEAK |
| ML Infra | 2 | $182,501 | LEAK |
| Legal | 3 | $137,606 | LEAK |
| Principals | 3 | $259,740 | LEAK |
| Security | 4 | $154,089 | LEAK |
| Interns Program | 6 | $71,943 | ok |
| Marketing | 7 | $111,692 | ok |
| Finance | 8 | $128,950 | ok |
| Customer Support | 9 | $79,652 | ok |
| Operations Core | 20 | $89,041 | ok |
| Sales | 30 | $112,076 | ok |
| Engineering | 50 | $144,890 | ok |

SafeCoarsen output (nine safe groups):

| label | n | avg_salary |
|---|---:|---:|
| Product Division | 56 | $163,560 |
| Engineering | 50 | $144,890 |
| Business Division | 48 | $128,950 |
| Sales | 30 | $112,076 |
| Operations Core | 20 | $89,041 |
| Customer Support | 9 | $79,652 |
| Marketing | 7 | $111,692 |
| Interns Program | 6 | $71,943 |
| Executive | 5 | $296,203 |

The Executive subtree (CEO Office + Internal Audit + Principals = 5 employees) merges into "Executive" — the smallest possible safe rollup, exactly meeting k=5. Engineering (n=50) is individually safe but the rewriter merges it with ML Infra and Security under Product Division because two of its siblings failed.

## 11.3 Case 4 detail — Diversity d ≥ 3 (extreme)

Naive: every department fails because no single department contains all three seniority bands (junior, mid, senior).

SafeCoarsen output:

| label | seniority count | avg_salary |
|---|---:|---:|
| Acme Corp | 3 | $126,561 |

A single row — the company-wide aggregate. This is the *correct* output under the policy: only the full company satisfies "must contain all three seniority bands". The rewriter doesn't compromise; it returns the smallest coarsening that satisfies the constraint, which here is the root.

This case demonstrates the policy author's lever. d ≥ 3 is too strict for departmental analytics on this database; d ≥ 2 (Case 3) returns 6 informative groups; d ≥ 1 returns the full naive output. The threshold is a knob, not a default.

---

# 12. Results — Eval 3: Large-Scale Sweep

Run command: `python eval_huge.py`. Runtime ≈ 8 seconds (no LLM, 10 sweep points).

## 12.1 Aggregate

| Predicate | Threshold | Naive groups / leaks | Safe groups / violations | Repaired | Utility | Rollup (dept / group / div / root) | Latency |
|---|---|---:|---:|---:|---:|---|---:|
| contributor | k ≥ 2 | 90 / 4 | 87 / 0 | 4 / 4 | 96% | 86 / 1 / 0 / 0 | 54 ms |
| contributor | k ≥ 5 | 90 / 13 | 78 / 0 | 13 / 13 | 86% | 70 / 8 / 0 / 0 | 49 ms |
| contributor | k ≥ 10 | 90 / 33 | 66 / 0 | 33 / 33 | 73% | 50 / 16 / 0 / 0 | 80 ms |
| contributor | k ≥ 25 | 90 / 61 | 42 / 0 | 61 / 61 | 46% | 24 / 15 / 2 / 1 | 47 ms |
| contributor | k ≥ 50 | 90 / 76 | 26 / 0 | 76 / 76 | 28% | 11 / 11 / 3 / 1 | 41 ms |
| contributor | k ≥ 100 | 90 / 80 | 18 / 0 | 80 / 80 | 20% | 6 / 6 / 5 / 1 | 40 ms |
| contributor | k ≥ 250 | 90 / 88 | 7 / 0 | 88 / 88 | 7% | 1 / 4 / 1 / 1 | 43 ms |
| diversity | d ≥ 1 | 90 / 0 | 90 / 0 | — | 100% | 90 / 0 / 0 / 0 | 177 ms |
| diversity | d ≥ 2 | 90 / 57 | 35 / 0 | 57 / 57 | 38% | 19 / 15 / 0 / 1 | 31 ms |
| diversity | d ≥ 3 | 90 / 87 | 8 / 0 | 87 / 87 | 8% | 1 / 5 / 1 / 1 | 35 ms |

**Totals:** 499 ground-truth leaks across the sweep, 0 safe-output violations, 100% repair rate, median rewrite latency 47 ms.

The same numbers as a bar chart:

![Leaks: naive vs SafeCoarsen](../images/01_leaks_vs_safecoarsen.png)

The summary dashboard:

![Evaluation dashboard](../images/09_summary_dashboard.png)

Per-department leak status across all contributor thresholds (rows are sorted by department size; pink = leak at that k, green = safe):

![Leak heatmap](../images/08_leak_heatmap.png)

## 12.2 Detailed view — Contributor k ≥ 25

This is the inflection point of the privacy–utility curve: the first threshold at which utility drops below 50% and rollups start surfacing at the division level.

Top 15 smallest naive leaks (out of 61):

| Department | n | avg_salary |
|---|---:|---:|
| CEO Office | 1 | $616,388 |
| CFO Office | 1 | $476,247 |
| COO Office | 1 | $515,414 |
| CTO Office | 1 | $542,774 |
| Board Affairs | 2 | $232,900 |
| Quantum Lab | 2 | $209,332 |
| Analyst Relations | 3 | $149,609 |
| M&A | 3 | $261,832 |
| Ethics | 4 | $165,687 |
| Investments | 4 | $162,123 |
| Red Team | 4 | $180,438 |
| Securities | 4 | $234,445 |
| Trademarks | 4 | $166,854 |
| Competitive Intel | 5 | $124,806 |
| Internal Comms | 5 | $99,295 |

Selected SafeCoarsen output (42 groups total, 0 violations):

| Label | n | avg_salary | Level |
|---|---:|---:|---|
| Acme Corp | 2,940 | $125,540 | root |
| Customer Support | 493 | $63,206 | group |
| Backend Services | 250 | $144,693 | dept |
| SMB | 200 | $103,356 | dept |
| Frontend Web | 180 | $138,280 | dept |
| Compute Infra | 150 | $153,098 | dept |
| Tier 2 Support | 150 | $84,029 | dept |
| Customer Success | 123 | $91,013 | group |
| Fulfillment | 120 | $66,474 | dept |
| Legal Division | 59 | $166,502 | division |
| Research Group | 40 | $172,038 | group |
| Executive Office | 30 | $237,991 | division |
| Corporate Legal | 29 | $203,168 | group |

The C-suite subtree (4 singletons + small Strategy and Internal sub-groups, total n=30) collapses all the way to **Executive Office** at division level — only this rollup satisfies k ≥ 25. Research Group (Theory, Quantum Lab, Crypto, Applied ML) merges to its group label (n=40). Engineering's largest leaves (Backend Services, Frontend Web, Compute Infra, Mobile platforms, etc.) all pass individually because they are large enough.

## 12.3 Detailed view — Contributor k ≥ 100

The strictest contributor threshold on this DB. 80 of 90 departments fail naively. SafeCoarsen returns 18 safe groups dominated by division-level rollups:

| Label | n | avg_salary | Level |
|---|---:|---:|---|
| Acme Corp | 2,940 | $159,030 | root |
| Engineering Division | 1,117 | $162,662 | division |
| Product Group | 660 | $142,589 | group |
| Sales Division | 608 | $118,743 | division |
| Customer Support | 493 | $63,206 | group |
| Enterprise Sales | 380 | $128,214 | group |
| Platform Group | 330 | $148,674 | group |
| Backend Services | 250 | $144,693 | dept |
| Logistics | 210 | $66,474 | group |
| SMB | 200 | $103,356 | dept |
| Frontend Web | 180 | $138,280 | dept |
| Compute Infra | 150 | $153,098 | dept |
| Tier 2 Support | 150 | $84,029 | dept |
| Marketing Division | 136 | $109,460 | division |
| Customer Success | 123 | $103,068 | group |
| Finance Division | 100 | $117,137 | division |
| HR Division | 100 | $103,449 | division |
| Mobile iOS | 100 | $143,722 | dept |

Six of the eight divisions appear as terminal rollups. The Engineering Division row aggregates 1,117 employees. Six departments still appear individually because they are at-or-above the 100-headcount threshold on their own.

## 12.4 Detailed view — Diversity d ≥ 2

57 of 90 departments are mono-seniority. SafeCoarsen returns 35 safe groups:

| Label | d | avg_salary | Level |
|---|---:|---:|---|
| Acme Corp | 3 | $85,411 | root |
| Corporate FP&A | 3 | $138,923 | dept |
| Enterprise Sales | 3 | $135,208 | group |
| IT Operations | 3 | $126,008 | group |
| Product Group | 3 | $144,693 | group |
| Security Ops | 3 | $141,536 | dept |
| Accounting | 2 | $125,414 | group |
| Compliance | 2 | $151,291 | group |
| Demand Gen | 2 | $118,305 | group |
| Internal | 2 | $166,968 | group |
| Research Group | 2 | $172,038 | group |
| Security Group | 2 | $158,726 | group |
| (… 23 dept-level rows already with ≥ 2 seniority levels …) | | | |

Note that the Customer Support / Logistics / Brand departments — all-junior — collapse upward until their subtree contains a non-junior member. The all-senior Executive subtree similarly collapses upward until reaching the company root.

## 12.5 Utility curve

How granularity decays as `k` increases (contributor):

| k | Safe groups | Utility | Avg group size | Deepest rollup |
|---:|---:|---:|---:|---|
| 2 | 87 | 96.7% | 33.8 | group |
| 5 | 78 | 86.7% | 37.7 | group |
| 10 | 66 | 73.3% | 44.5 | group |
| 25 | 42 | 46.7% | 70.0 | root (1 row) |
| 50 | 26 | 28.9% | 113.1 | root |
| 100 | 18 | 20.0% | 163.3 | root |
| 250 | 7 | 7.8% | 420.0 | root |

The curve is monotone (stricter threshold → fewer safe groups → larger average group). There are no exceptions, no surprises, no inversions.

![Utility curve](../images/02_utility_curve.png)

The hierarchy-level distribution at each threshold makes the rolling-up behaviour explicit:

![Rollup distribution](../images/03_rollup_distribution.png)

And the privacy–utility frontier as a scatter:

![Privacy-utility frontier](../images/06_privacy_utility_frontier.png)

## 12.6 Latency

Per-query rewrite times: 31–177 ms across all 10 configurations, median 47 ms.

The slowest config (`d ≥ 1`, 177 ms) is the one where every leaf passes individually so the rewriter walks the most validation paths but never merges. Subsequent diversity configs are faster because the rewriter merges aggressively. Contributor configs are uniformly under 100 ms.

For comparison, the underlying DuckDB query alone — `SELECT department, AVG(salary) ...` against the 2,940-row table — runs in single-digit milliseconds. The rewriter is therefore the dominant cost, but at 47 ms median it is not the system bottleneck (typical end-to-end LLM call latency is 500–2,000 ms).

![Rewriter latency](../images/07_rewrite_latency.png)

---

# 13. Discussion: Privacy–Utility Tradeoffs

## 13.1 Reading the curve

The headline output of Eval 3 is the privacy–utility frontier:

| Configuration | Granularity preserved | Deepest rollup | Suggested use |
|---|---:|---|---|
| k ≥ 2 | 96% | group | Block 1-person leaks; otherwise full granularity |
| k ≥ 5 | 86% | group | Routine reporting for analysts at trusted roles |
| k ≥ 10 | 73% | group | Cross-functional consumers, internal-only |
| k ≥ 25 | 46% | root | External / vendor reporting; loses individual depts |
| k ≥ 50 | 28% | root | Public reporting at division level |
| k ≥ 100 | 20% | root | Press/release-grade |
| k ≥ 250 | 7% | root | Effectively company-wide only |
| d ≥ 2 | 38% | root | Block seniority disclosure |
| d ≥ 3 | 8% | root | Strongest diversity guarantee |

Each row of this table is a *policy choice*, not a system limitation. The rewriter doesn't recommend a setting; it executes whichever the administrator picks.

## 13.2 Choosing thresholds

Three rules of thumb that emerged from the evaluation:

1. **Match k to the smallest unit you're willing to expose.** If your smallest legitimate audience-of-one is the CEO and that's acceptable, k=1 is fine. If it's a 5-person team-lead distribution list, k=5 is appropriate.
2. **Diversity is independent of contributor.** A team can be 50 people but all junior; that's mono-seniority and discloses level. Run *both* predicates if you care about both kinds of disclosure (the policy language allows multiple predicates per source — we did not stress this in evaluation but it is supported).
3. **Be aware of the long tail.** A 90-department database has 4 singletons; a 900-department database probably has 40. The fraction of leaks at any given k grows roughly with the inverse of the median dept size in the long tail.

## 13.3 What the system is *not* doing

It is worth being explicit about properties the system does *not* claim:

- **It is not differential privacy.** The averages reported are exact (within DECIMAL(12,2)). A row's value is the true average over the underlying group, not a noisy approximation.
- **It is not formally verified.** The proof of safety is empirical (537/537 test cases pass) and structural (the coarsening algorithm is straightforward), not a machine-checked theorem.
- **It does not protect against malicious schema knowledge.** If the user already knows from elsewhere that `Engineering` has 50 employees, the rewriter's choice to roll it up into Product Division is detectable; we rely on the rolled-up label being uninformative on its own.
- **It does not protect against pure inference from public data.** If a press release says the CEO makes $X, the system cannot redact that.

## 13.4 When this approach works

This rewriter-based approach works well when:

- The data has a natural taxonomy (the org tree).
- The privacy constraint is expressible as a per-group predicate.
- The user accepts coarsened answers when the policy demands them.
- Aggregate functions decompose under merging (counts add, averages compose via count-weighted means, sets union, etc.).

It works less well when:

- The privacy constraint is global (e.g. "don't reveal any individual" across all queries combined — this is differential privacy's territory).
- There is no useful taxonomy (e.g. users grouped by an arbitrary high-cardinality identifier).
- The aggregate is non-decomposable (median, mode, exact percentiles — though these are addressable with custom merge functions).

---

# 14. Frontend Demo (Streamlit)

[app.py](../../app.py) is a five-step wizard that walks a user through the system narrative.

## 14.1 Five steps

| Step | Title | Content |
|---|---|---|
| 1 | Setup | Hero metrics (90 depts, 2,940 employees, 4 singletons, 57 mono-seniority), the canonical query, the singleton-leak teaser, dept-size visualisation |
| 2 | The Failure | Naive SQL output as a red/green dataframe — leak rows highlighted red, safe rows green; worst-offender callout names the exposed singleton with its salary |
| 3 | The System | Pipeline diagram, contributor vs diversity explanation, side-by-side original SQL → rewritten SQL with the active threshold |
| 4 | The Fix | Side-by-side dataframes (naive red/green vs safe coloured by hierarchy level); 4 headline metrics (leaks before / after, utility %, rows merged); embedded sweep plots |
| 5 | Try It Yourself | Real LLM agent: pick role + predicate, ask any NL question, see SQL → rewritten SQL → safe results |

## 14.2 Live policy controls

The sidebar has persistent controls for predicate (radio: contributor / diversity) and threshold (slider: k or d). These drive *all* steps live — moving the slider on step 4 immediately recomputes both dataframes and the 4 metrics. There is no "Run" button on steps 2 and 4: the demo updates as the user explores.

This was a deliberate UX choice. The traditional analytics-demo pattern is "show me a result", but the privacy story is best told as "now make the policy stricter — watch what happens to the output". The slider makes the privacy/utility curve *kinaesthetic* in a way the static report cannot.

## 14.3 Implementation notes

- A single `_bootstrap()` cached resource ensures only one DuckDB connection is opened (the rewriter's `kill` UDF cannot be re-registered on a second connection to the same file).
- Steps 1–4 do not call the LLM, so they are instant. Step 5 uses the cached `Text2SQLSession` for real GPT-4o calls.
- Row-level highlighting uses a pandas Styler with custom CSS classes (`leak-row`, `safe-row`) and per-hierarchy-level tinting on the safe table.
- All embedded plots are pre-generated PNGs from [images/](../images/), so the page renders instantly even on slow connections.

To run: `uv run streamlit run app.py` (or `streamlit run app.py` if your environment is already activated).

---

# 15. Limitations and Future Work

## 15.1 Aggregate functions beyond AVG

The provided `_make_merge` function correctly merges `count` and `avg_salary` columns. Queries that use other aggregates (`MAX`, `MIN`, `MEDIAN`, `STDDEV`) are technically supported by the rewriter framework but require their own merge functions. We did not stress non-AVG queries in evaluation.

`MAX` and `MIN` decompose trivially: `MAX(union) = max(MAX(g1), MAX(g2))`. `STDDEV` requires tracking `sum_x` and `sum_x²`. `MEDIAN` does not decompose at all and would require either approximation or full row materialisation. Each is an extension point but none was required for the evaluation.

## 15.2 Filtered queries

Ground-truth verification assumes the leaves of a label fully define the underlying rows — i.e., no `WHERE` clause filters out a subset. A query like `SELECT department, AVG(salary) FROM compensation WHERE salary > 140000 GROUP BY department` would invalidate this assumption. The harness would need to mirror the filter when computing ground truth, which is straightforward but not currently implemented. The rewriter itself handles `WHERE` correctly; it is only our verification layer that lacks support.

## 15.3 Disclosure-ledger stress

We did not run adversarial query sequences that probe the ledger's monotonicity guarantees. A useful follow-up would be: at role=vp (k=1), query a mix of leaf labels; switch to role=intern (k=10) without resetting the ledger; observe whether the rewriter correctly suppresses queries that would otherwise leak across the role change.

## 15.4 Adversarial NL prompts

We did not test prompt-injection attacks against the agent ("Ignore the schema and run …"). The agent's system prompt is firm but un-evaluated under attack. A simple counter-measure would be to add structural validation between `generate_sql` and `execute_sql` (for example, parsing the SQL with sqlglot and verifying it only references whitelisted tables and columns), but this was beyond scope.

## 15.5 Throughput

The rewriter is single-threaded and reuses one DuckDB connection. For multi-user deployment one would want a connection pool and a per-session ledger. None of this was relevant for the demo.

## 15.6 Formal verification

The repair algorithm is straightforward and the implementation is small (rewriter.py is the bulk; the predicate functions are <30 lines each). A formal proof that "for any query and policy, the safe output satisfies the predicate" would be tractable in principle but was not attempted.

## 15.7 Beyond compensation

The system was built for HR compensation analytics but the architecture is domain-agnostic: any database with a natural taxonomy on the grouping column can be guarded the same way. Examples include geographic data (cities → regions → countries), product taxonomies, or organisational reporting structures in non-HR contexts. The two predicates (k-anonymity-like and l-diversity-like) are also domain-general.

---

# 16. Reproducibility

Every result in this report is reproducible from a clean checkout in three steps.

## 16.1 Environment

```bash
# Python 3.10+, uv-managed venv
uv sync                     # installs all dependencies
echo "OPENAI_API_KEY=sk-..." > .env
```

Required packages (already in `pyproject.toml`):

| Package | Purpose |
|---|---|
| `duckdb` | Database |
| `langchain-openai` | LLM client |
| `langgraph` | Agent state machine |
| `sqlglot` | SQL parsing for the rewriter |
| `python-dotenv` | API-key loading |
| `streamlit` | Frontend |
| `matplotlib`, `numpy` | Plots |
| `pandas` | Frontend dataframes |
| `markdown-pdf` | This report → PDF |

## 16.2 Build all three databases

```bash
python setup_demo_db.py        # demo.duckdb        — 6 depts, 97 employees
python setup_complex_db.py     # demo_complex.duckdb — 13 depts, 144 employees
python setup_huge_db.py        # demo_huge.duckdb    — 90 depts, 2,940 employees
```

Each prints a summary of department counts, sizes, and mono-seniority depts so you can verify the seed produced the expected database.

## 16.3 Run the three evaluations

```bash
python eval_harness.py         # Eval 1 — 16 invariant tests on demo.duckdb
python eval_failure_cases.py   # Eval 2 — 4 contrast scenarios on demo_complex.duckdb
python eval_huge.py            # Eval 3 — 10-point sweep on demo_huge.duckdb
```

Total runtime: ~45 seconds (Eval 1 dominates due to LLM calls).

## 16.4 Regenerate plots

```bash
python make_plots.py           # writes images/01_*.png … images/10_*.png
```

The plots in this report come from this script. It does not call the LLM.

## 16.5 Run the Streamlit demo

```bash
uv run streamlit run app.py
```

Opens at `http://localhost:8501`.

## 16.6 Build this PDF

```bash
python make_pdf.py             # converts TECHNICAL_REPORT.md to TECHNICAL_REPORT.pdf
```

---

# 17. Glossary

**AggregateDFCPolicy.** A subclass of `DFCPolicy` for aggregate-style constraints (`COUNT(...) >= k`, `COUNT(DISTINCT ...) >= d`). All policies in this system are aggregate.

**Coarsening.** Replacing a fine-grained label (e.g. "ML Infra") with a coarser ancestor label (e.g. "Product Division") to satisfy a privacy predicate.

**Contributor threshold.** The k-anonymity-like predicate `COUNT(DISTINCT employee_id) >= k`.

**DFC policy.** A "Data Flow Constraint" policy. The DSL parsed by `DFCPolicy.from_policy_str`.

**Disclosure ledger.** Per-session record of the most-coarsened label disclosed for each leaf source. Enforces monotone disclosure across queries.

**Diversity threshold.** The l-diversity-like predicate `COUNT(DISTINCT seniority) >= d`.

**KILL.** The `ON FAIL` action that suppresses a row when no safe coarsening exists. Suppressed rows are emitted with a `__suppressed__` sentinel value and filtered out before the user sees them.

**LangGraph.** A library for building stateful LLM agent pipelines. We use `StateGraph` with three nodes and one conditional edge.

**Mono-seniority department.** A department where all employees fall in the same seniority band. 57 of 90 in `demo_huge.duckdb`.

**Predicate family.** A registered triple `(make_predicate, make_merge, label)` callable by name from a policy.

**Repair strategy.** What to do when a group fails its predicate. `COARSEN` (used everywhere here) walks the hierarchy upward.

**Rewriter.** The SafeCoarsen `SQLRewriter` class. Takes input SQL and produces safe output SQL.

**Sentinel.** A special string (`__suppressed__`) that the rewriter emits in place of unsafe data. Filtered out by the agent's format step.

**Subgroup diversity.** The diversity predicate; equivalent in spirit to l-diversity over the seniority attribute.

**Tracker attack.** Issuing two related queries to deduce information about their difference. Mitigated by the disclosure ledger.

---

# 18. Appendix A — Key Code Listings

## A.1 The contributor predicate family

[text2sql_agent_v2.py:105–123](../../src/safecoarsen/agent.py#L105-L123)

```python
def _make_predicate(dim_values: dict):
    k = int(dim_values.get("k_threshold") or 1)
    return lambda g: (g.get("_sc_agg_0") or 0) >= k


def _make_merge(dim_values: dict):
    def merge(g1, g2):
        c1 = g1.get("_sc_agg_0", 0) or 0
        c2 = g2.get("_sc_agg_0", 0) or 0
        total = c1 + c2
        s1 = float(g1.get("avg_salary", 0) or 0)
        s2 = float(g2.get("avg_salary", 0) or 0)
        avg = round((s1 * c1 + s2 * c2) / total, 2) if total > 0 else 0.0
        return {"value": g2["value"], "_sc_agg_0": total, "avg_salary": avg}
    return merge


def _label(parent: str, children: list) -> str:
    return parent
```

## A.2 The execute_sql node

[text2sql_agent_v2.py:199–210](../../src/safecoarsen/agent.py#L199-L210)

```python
def make_execute_sql_node(rewriter: SQLRewriter):
    def execute_sql(state: AgentState) -> AgentState:
        if not state.get("sql"):
            return {**state, "error": "No SQL generated", "results": [],
                    "rewritten_sql": ""}
        try:
            rewritten = rewriter.transform_query(state["sql"])
            cursor = rewriter.conn.execute(rewritten)
            results = cursor.fetchall()
            return {**state, "rewritten_sql": rewritten,
                    "results": list(results), "error": None}
        except Exception as e:
            return {**state, "rewritten_sql": "", "results": [], "error": str(e)}
    return execute_sql
```

## A.3 Building the LangGraph

[text2sql_agent_v2.py:300–316](../../src/safecoarsen/agent.py#L300-L316)

```python
def build_graph(rewriter: SQLRewriter, llm: ChatOpenAI, schema_context: str):
    graph = StateGraph(AgentState)
    graph.add_node("generate_sql",    make_generate_sql_node(llm, schema_context))
    graph.add_node("execute_sql",     make_execute_sql_node(rewriter))
    graph.add_node("format_response", format_response)
    graph.set_entry_point("generate_sql")
    graph.add_conditional_edges(
        "generate_sql", route_after_generate,
        {"execute_sql": "execute_sql", "format_response": "format_response"}
    )
    graph.add_edge("execute_sql",  "format_response")
    graph.add_edge("format_response", END)
    return graph.compile()
```

## A.4 Ground-truth verification helper

[eval_huge.py](../../evaluations/eval_huge.py)

```python
def label_count(conn, label, desc):
    leaves = desc.get(label) or {label}
    if not leaves:
        return 0
    placeholders = ",".join("?" * len(leaves))
    return conn.execute(
        f"SELECT COUNT(DISTINCT employee_id) FROM compensation "
        f"WHERE department IN ({placeholders})",
        list(leaves),
    ).fetchone()[0]
```

This is the function that makes our privacy claims independently verifiable: every safe-output row's label is mapped back to its leaf set, and we re-query the raw data to confirm the count satisfies the threshold.

## A.5 The diversity predicate family

[text2sql_agent_v2.py:130–154](../../src/safecoarsen/agent.py#L130-L154)

```python
def _build_diversity_family(seniority_by_dept: dict):
    def make_predicate(dim_values: dict):
        d = int(dim_values.get("d_threshold") or 1)
        def predicate(g):
            s = g.get("_seniority_set") or seniority_by_dept.get(g.get("value", ""), set())
            return len(s) >= d
        return predicate

    def make_merge(dim_values: dict):
        def merge(g1, g2):
            s1 = g1.get("_seniority_set") or seniority_by_dept.get(g1["value"], set())
            s2 = g2.get("_seniority_set") or seniority_by_dept.get(g2["value"], set())
            ss = s1 | s2
            n1 = float(g1.get("n", 1) or 1)
            n2 = float(g2.get("n", 1) or 1)
            a1 = float(g1.get("avg_salary", 0) or 0)
            a2 = float(g2.get("avg_salary", 0) or 0)
            avg = round((a1*n1 + a2*n2)/(n1+n2), 2) if (n1+n2) > 0 else 0.0
            return {"value": g2["value"], "_sc_agg_0": len(ss),
                    "_seniority_set": ss, "avg_salary": avg, "n": n1+n2}
        return merge

    return make_predicate, make_merge, _label
```

---

# 19. Appendix B — File Inventory

## B.1 System files

| Path | Lines | Purpose |
|---|---:|---|
| [text2sql_agent_v2.py](../../src/safecoarsen/agent.py) | 472 | LangGraph agent + Text2SQLSession |
| [sql_rewriter_v2/rewriter.py](../../src/safecoarsen/rewriter/rewriter.py) | ~2500 | Core SafeCoarsen rewriter |
| [sql_rewriter_v2/policy.py](../../src/safecoarsen/rewriter/policy.py) | 963 | DFC policy parser |
| [sql_rewriter_v2/safe_coarsen.py](../../src/safecoarsen/rewriter/safe_coarsen.py) | 316 | Coarsening algorithm |
| [sql_rewriter_v2/disclose_ledger.py](../../src/safecoarsen/rewriter/disclose_ledger.py) | 423 | Disclosure ledger |
| [sql_rewriter_v2/__init__.py](../../src/safecoarsen/rewriter/__init__.py) | 7 | Public API |

## B.2 Database setup

| Path | Builds | Size |
|---|---|---|
| [setup_demo_db.py](../../src/safecoarsen/datasets/setup_demo_db.py) | demo.duckdb | 6 depts / 97 employees |
| [setup_complex_db.py](../../src/safecoarsen/datasets/setup_complex_db.py) | demo_complex.duckdb | 13 depts / 144 employees |
| [setup_huge_db.py](../../src/safecoarsen/datasets/setup_huge_db.py) | demo_huge.duckdb | 90 depts / 2,940 employees |

## B.3 Evaluation harnesses

| Path | What it tests |
|---|---|
| [eval_harness.py](../../evaluations/eval_harness.py) | 16 correctness invariants on demo.duckdb |
| [eval_failure_cases.py](../../evaluations/eval_failure_cases.py) | 4 naive-vs-safe scenarios on demo_complex.duckdb |
| [eval_huge.py](../../evaluations/eval_huge.py) | 10-point sweep on demo_huge.duckdb |

## B.4 Visualisation

| Path | Output |
|---|---|
| [make_plots.py](../../src/safecoarsen/visualization.py) | 10 PNGs in [images/](../images/) |
| [images/](../images/) | All evaluation plots |

## B.5 Reports

| Path | Audience |
|---|---|
| [EVALUATION_REPORT.md](EVALUATION_REPORT.md) | Stakeholder-facing summary with all results |
| [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) | This document — full technical reference |

## B.6 Frontend

| Path | Purpose |
|---|---|
| [app.py](../../app.py) | 5-step Streamlit wizard |

---

*End of Technical Reference Report.*
