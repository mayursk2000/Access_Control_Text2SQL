"""text2sql_agent.py — LangGraph-based Text2SQL agent for SafeCoarsen demo.

The agent converts natural language questions to SQL, runs them through
the SafeCoarsen rewriter, and returns coarsened results appropriate for
the current requester role. The agent has zero awareness of SafeCoarsen —
it just generates SQL. The system intercepts, repairs, and returns safe output.
"""

from __future__ import annotations

import os
from typing import TypedDict, Optional

import duckdb
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END

from safecoarsen.rewriter import SQLRewriter, DFCPolicy, Resolution, DisclosureLedger, build_hierarchy_dict


# ---------------------------------------------------------------------------
# Schema context — built dynamically from DB at startup
# ---------------------------------------------------------------------------

def build_schema_context(dept_names: list[str], seniority_levels: list[str]) -> str:
    dept_list = ", ".join(sorted(dept_names))
    seniority_list = ", ".join(sorted(seniority_levels))
    return f"""
You are a SQL generator for an HR analytics system. Your ONLY job is to convert analytical questions about compensation data into DuckDB SQL.

Available tables:

  compensation (
      employee_id  VARCHAR,   -- unique employee identifier
      department   VARCHAR,   -- department name: {dept_list}
      salary       DECIMAL    -- annual salary in USD
      seniority    VARCHAR    -- seniority level: {seniority_list}
  )

  dept_hierarchy (
      node    VARCHAR,   -- department or division name
      parent  VARCHAR    -- parent in the org tree (NULL = root)
  )

Rules:
- Return ONLY the SQL query, no explanation, no markdown, no backticks
- Always qualify column names with table names
- Use DuckDB syntax
- For salary questions (including "earnings", "pay", "compensation", "ranges", "spread") use AVG(compensation.salary), MIN(compensation.salary), or MAX(compensation.salary)
- For headcount questions (including "employees", "headcount", "staff", "people", "how many") use COUNT(DISTINCT compensation.employee_id)
- When using GROUP BY, ALWAYS include at least one aggregate in SELECT even if the question only asks which departments qualify
- ALWAYS GROUP BY compensation.department when summarising by department or division
- NEVER join dept_hierarchy for salary or headcount queries — always use compensation.department directly
- Only use dept_hierarchy when the question specifically asks about org structure or reporting relationships
- Department names in WHERE clauses must be exactly one of: {dept_list} — never use division labels like "Product Division" or "Business Division"
- If the question is NOT about compensation data (e.g. greetings, general chat, org structure questions),
  return exactly: NOT_ANALYTICAL
"""


# ---------------------------------------------------------------------------
# Policy config
# ---------------------------------------------------------------------------

POLICY_CONTRIBUTOR = (
    "SOURCES compensation "
    "DIMENSION users "
    "HIERARCHY dept_hierarchy "
    "REPAIR COARSEN "
    "IDENTIFIER compensation.employee_id "
    "PREDICATE contributor_threshold "
    "CONSTRAINT COUNT(DISTINCT compensation.employee_id) >= MAX(users.k_threshold) "
    "ON FAIL KILL "
    "DESCRIPTION Contributor threshold with SafeCoarsen coarsening"
)

POLICY_DIVERSITY = (
    "SOURCES compensation "
    "DIMENSION users "
    "HIERARCHY dept_hierarchy "
    "REPAIR COARSEN "
    "PREDICATE subgroup_diversity "
    "CONSTRAINT COUNT(DISTINCT compensation.seniority) >= MAX(users.d_threshold) "
    "ON FAIL KILL "
    "DESCRIPTION Subgroup diversity with SafeCoarsen coarsening"
)

POLICIES = {
    "contributor": POLICY_CONTRIBUTOR,
    "diversity":   POLICY_DIVERSITY,
}

ROLE_K = {
    "vp":        1,
    "associate": 5,
    "intern":    10,
}


# ---------------------------------------------------------------------------
# contributor_threshold family — k read from dim_values at query time
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# subgroup_diversity family — seniority sets captured from DB at startup
# ---------------------------------------------------------------------------

def _build_diversity_family(seniority_by_dept: dict):
    def make_predicate(dim_values: dict):
        d = int(dim_values.get("d_threshold") or 1)
        def predicate(g):
            s = g.get("_seniority_set") or seniority_by_dept.get(g.get("value", ""), set())
            return len(s) >= d
        return predicate

    def make_merge(dim_values: dict):
        def merge(g1, g2):
            s1 = g1.get("_seniority_set") or seniority_by_dept.get(g1.get("value", ""), set())
            s2 = g2.get("_seniority_set") or seniority_by_dept.get(g2.get("value", ""), set())
            seniority_set = s1 | s2
            n1 = float(g1.get("n", 1) or 1)
            n2 = float(g2.get("n", 1) or 1)
            avg1 = float(g1.get("avg_salary", 0) or 0)
            avg2 = float(g2.get("avg_salary", 0) or 0)
            avg = round((avg1 * n1 + avg2 * n2) / (n1 + n2), 2) if (n1 + n2) > 0 else 0.0
            return {
                "value": g2["value"], "_sc_agg_0": len(seniority_set),
                "_seniority_set": seniority_set, "avg_salary": avg, "n": n1 + n2,
            }
        return merge

    return make_predicate, make_merge, _label


# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    question:      str
    sql:           str
    rewritten_sql: str
    results:       list
    error:         Optional[str]
    role:          str
    k:             int


# ---------------------------------------------------------------------------
# Node: generate SQL from natural language
# ---------------------------------------------------------------------------

def make_generate_sql_node(llm: ChatOpenAI, schema_context: str):
    def generate_sql(state: AgentState) -> AgentState:
        messages = [
            SystemMessage(content=schema_context),
            HumanMessage(content=state["question"]),
        ]
        response = llm.invoke(messages)
        sql = response.content.strip()
        if sql.startswith("```"):
            lines = sql.splitlines()
            sql = "\n".join(
                l for l in lines
                if not l.strip().startswith("```")
            ).strip()
        if sql.strip().upper() == "NOT_ANALYTICAL":
            return {**state, "sql": "", "error": "NOT_ANALYTICAL"}
        return {**state, "sql": sql, "error": None}
    return generate_sql


# ---------------------------------------------------------------------------
# Node: execute SQL through SafeCoarsen rewriter
# ---------------------------------------------------------------------------

def make_execute_sql_node(rewriter: SQLRewriter):
    def execute_sql(state: AgentState) -> AgentState:
        if not state.get("sql"):
            return {**state, "error": "No SQL generated", "results": [], "rewritten_sql": ""}
        try:
            rewritten = rewriter.transform_query(state["sql"])
            cursor = rewriter.conn.execute(rewritten)
            results = cursor.fetchall()
            return {**state, "rewritten_sql": rewritten, "results": list(results), "error": None}
        except Exception as e:
            return {**state, "rewritten_sql": "", "results": [], "error": str(e)}
    return execute_sql


# ---------------------------------------------------------------------------
# Node: format and print response
# ---------------------------------------------------------------------------

def format_response(state: AgentState) -> AgentState:
    role = state.get("role", "unknown")
    k    = state.get("k", "?")

    if state.get("error") == "NOT_ANALYTICAL":
        print(f"\nAI: I'm an HR analytics assistant. Ask me about salaries, "
              f"headcounts, or department data.")
        return state

    print("AI: Let me look that up...", flush=True)
    print(f"\n[Role: {role.upper()}  k_threshold={k}]")

    print("\nGenerated SQL:")
    for line in state.get("sql", "").splitlines():
        print(f"  {line}")

    print("\nRewritten SQL (after SafeCoarsen):")
    rewritten = state.get("rewritten_sql", "")
    error = state.get("error", "")
    if rewritten:
        for line in rewritten.splitlines():
            print(f"  {line}")
    elif error and "KILLing" in error:
        print("  (blocked by disclosure ledger — all groups suppressed)")
    else:
        print("  (not rewritten — SafeCoarsen did not fire)")

    if error:
        print(f"\nError: {error}")
        return state

    results = state.get("results", [])
    if not results:
        print("\nNo results returned.")
        return state

    results = [
        row for row in results
        if not any(str(v) == "__suppressed__" for v in row)
    ]

    if not results:
        print("\nNo results returned.")
        return state

    print(f"\nResults ({len(results)} groups):")
    for row in results:
        parts = []
        for v in row:
            if isinstance(v, int):
                parts.append(f"{v:>12,}")
            elif isinstance(v, float) or (
                hasattr(v, '__class__') and v.__class__.__name__ == 'Decimal'
            ):
                try:
                    fv = float(v)
                    if fv == int(fv) and abs(fv) < 1_000_000:
                        parts.append(f"{int(fv):>12,}")
                    else:
                        parts.append(f"${fv:>12,.2f}")
                except (ValueError, TypeError):
                    parts.append(f"{str(v):<28s}")
            else:
                parts.append(f"{str(v):<28s}")
        print(f"  {'  |  '.join(parts)}")

    return state


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

def route_after_generate(state: AgentState) -> str:
    if state.get("error") == "NOT_ANALYTICAL":
        return "format_response"
    return "execute_sql"


# ---------------------------------------------------------------------------
# Build the LangGraph graph
# ---------------------------------------------------------------------------

def build_graph(rewriter: SQLRewriter, llm: ChatOpenAI, schema_context: str) -> any:
    graph = StateGraph(AgentState)

    graph.add_node("generate_sql",    make_generate_sql_node(llm, schema_context))
    graph.add_node("execute_sql",     make_execute_sql_node(rewriter))
    graph.add_node("format_response", format_response)

    graph.set_entry_point("generate_sql")
    graph.add_conditional_edges(
        "generate_sql",
        route_after_generate,
        {"execute_sql": "execute_sql", "format_response": "format_response"}
    )
    graph.add_edge("execute_sql",  "format_response")
    graph.add_edge("format_response", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Session manager
# ---------------------------------------------------------------------------

class Text2SQLSession:
    """Manages the SQLRewriter, policy, and role for an interactive session."""

    def __init__(
        self,
        db_path: str,
        openai_api_key: Optional[str] = None,
        *,
        connection: duckdb.DuckDBPyConnection | None = None,
    ):
        self.conn = connection if connection is not None else duckdb.connect(db_path)

        # Build disclosure ledger — enforces monotone disclosure across queries
        hier_rows = self.conn.execute(
            "SELECT node, parent FROM dept_hierarchy"
        ).fetchall()
        self._ledger = DisclosureLedger(build_hierarchy_dict(hier_rows))

        self.rewriter = SQLRewriter(conn=self.conn, ledger=self._ledger)
        self.rewriter.set_session_id("session")

        # Read schema facts from DB dynamically — no hardcoding
        dept_names = [
            row[0] for row in self.conn.execute(
                "SELECT DISTINCT department FROM compensation ORDER BY department"
            ).fetchall()
        ]
        seniority_levels = [
            row[0] for row in self.conn.execute(
                "SELECT DISTINCT seniority FROM compensation ORDER BY seniority"
            ).fetchall()
        ]
        self._schema_context = build_schema_context(dept_names, seniority_levels)

        self.llm = ChatOpenAI(
            model="gpt-4o",
            api_key=openai_api_key or os.environ["OPENAI_API_KEY"],
            temperature=0,
        )
        self.graph = build_graph(self.rewriter, self.llm, self._schema_context)
        self._role      = "vp"
        self._k         = ROLE_K["vp"]
        self._predicate = "contributor"

        # Register contributor_threshold family
        self.rewriter.register_sc_family(
            name      = "contributor_threshold",
            predicate = _make_predicate,
            merge     = _make_merge,
            label     = _label,
        )

        # Register subgroup_diversity family — seed seniority sets from DB once
        seniority_by_dept = {}
        for dept, levels in self.conn.execute("""
            SELECT department, LIST(DISTINCT seniority)
            FROM compensation GROUP BY department
        """).fetchall():
            seniority_by_dept[dept] = set(levels)
        div_pred, div_merge, div_label = _build_diversity_family(seniority_by_dept)
        self.rewriter.register_sc_family(
            name      = "subgroup_diversity",
            predicate = div_pred,
            merge     = div_merge,
            label     = div_label,
        )

        # Register default policy (contributor)
        self.policy = DFCPolicy.from_policy_str(POLICY_CONTRIBUTOR)
        self.rewriter.register_policy(self.policy)

        # Seed dimension table
        self.conn.execute("DELETE FROM users")
        self.conn.execute(
            "INSERT INTO users (k_threshold, d_threshold) VALUES (?, ?)",
            [self._k, 1]
        )

    # ------------------------------------------------------------------
    # Role and predicate management
    # ------------------------------------------------------------------

    def set_role(self, role: str) -> bool:
        """Update role and k_threshold. Returns False if role unknown."""
        role = role.lower().strip()
        if role not in ROLE_K:
            return False
        self._role = role
        self._k    = ROLE_K[role]
        self.conn.execute("DELETE FROM users")
        self.conn.execute(
            "INSERT INTO users (k_threshold, d_threshold) VALUES (?, ?)",
            [self._k, 1]
        )
        self.reset_ledger()  # role switch = new session context
        return True

    def set_predicate(self, predicate: str) -> bool:
        """Switch the active predicate family. Returns False if unknown."""
        predicate = predicate.lower().strip()
        if predicate not in POLICIES:
            return False
        self._predicate = predicate
        for p in self.rewriter.get_dfc_policies():
            self.rewriter.delete_policy(
                sources=p.sources,
                constraint=p.constraint,
                on_fail=p.on_fail,
            )
        self.policy = DFCPolicy.from_policy_str(POLICIES[predicate])
        self.rewriter.register_policy(self.policy)
        self.reset_ledger()  # predicate switch = different safety model
        return True

    # ------------------------------------------------------------------
    # Run a single question
    # ------------------------------------------------------------------

    def ask(self, question: str) -> None:
        initial_state: AgentState = {
            "question":      question,
            "sql":           "",
            "rewritten_sql": "",
            "results":       [],
            "error":         None,
            "role":          self._role,
            "k":             self._k,
        }
        self.graph.invoke(initial_state)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        self.conn.close()

    @property
    def role(self) -> str:
        return self._role

    @property
    def k(self) -> int:
        return self._k

    @property
    def predicate(self) -> str:
        return self._predicate

    def ledger_state(self) -> dict:
        """Return current disclosure ledger state for this session."""
        return self._ledger.state("session")

    def reset_ledger(self) -> None:
        """Clear the disclosure ledger — fresh session."""
        self._ledger.reset("session")
