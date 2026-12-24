"""Small, inspectable query workflow for the public demo."""

from dataclasses import dataclass, field
from pathlib import Path

import sqlglot
from sqlglot import exp

from safecoarsen.demo_runtime import create_demo_connection
from safecoarsen.visualization import (
    build_descendants, filter_suppressed, open_session, set_thresholds, swap_policy,
)

SAMPLES = {
    "Average salary by department": "SELECT compensation.department, AVG(compensation.salary) AS average_salary FROM compensation GROUP BY compensation.department",
    "Employee count by department": "SELECT compensation.department, COUNT(DISTINCT compensation.employee_id) AS employees FROM compensation GROUP BY compensation.department",
    "Highest average salaries": "SELECT compensation.department, AVG(compensation.salary) AS average_salary FROM compensation GROUP BY compensation.department ORDER BY average_salary DESC",
}


def validate_query(sql: str) -> exp.Select:
    """Accept only the department aggregate query shape supported by this demo."""
    queries = sqlglot.parse(sql, read="duckdb")
    message = "Ask for a department-level salary summary or employee count."
    if len(queries) != 1 or not isinstance(queries[0], exp.Select):
        raise ValueError(message)
    query = queries[0]
    if any(query.find(kind) for kind in (exp.Join, exp.Subquery, exp.CTE, exp.Window)):
        raise ValueError(message)
    tables = list(query.find_all(exp.Table))
    if len(tables) != 1 or tables[0].name != "compensation" or any(
        tables[0].args.get(key) for key in ("db", "catalog", "alias")
    ):
        raise ValueError(message)
    group = query.args.get("group")
    if group is None or len(group.expressions) != 1:
        raise ValueError(message)
    department = group.expressions[0]
    first = query.expressions[0].unalias()
    if not all(isinstance(item, exp.Column) and item.name == "department" for item in (department, first)):
        raise ValueError(message)
    if not query.find(exp.AggFunc):
        raise ValueError(message)
    allowed_functions = {"AVG", "COUNT", "SUM", "MIN", "MAX", "ROUND", "CAST", "COALESCE"}
    if any(function.sql_name() not in allowed_functions for function in query.find_all(exp.Func)):
        raise ValueError(message)
    return query


@dataclass
class QueryComparison:
    sql: str
    rewritten_sql: str
    columns: list[str]
    raw_rows: list[tuple]
    safe_rows: list[tuple]
    raw_counts: list[int]
    safe_counts: list[int]
    threshold: int
    policy: str = "contributor"
    raw_diversities: list[int] = field(default_factory=list)
    safe_diversities: list[int] = field(default_factory=list)

    @property
    def raw_policy_values(self) -> list[int]:
        return self.raw_counts if self.policy == "contributor" else self.raw_diversities

    @property
    def safe_policy_values(self) -> list[int]:
        return self.safe_counts if self.policy == "contributor" else self.safe_diversities

    @property
    def small_groups(self) -> int:
        return sum(count < self.threshold for count in self.raw_policy_values)


class DemoEngine:
    def __init__(self, db_path: str | Path):
        self.conn = create_demo_connection(db_path)
        _, self.rewriter, self.ledger = open_session(str(db_path), connection=self.conn)
        self.descendants = build_descendants(self.conn)
        self.threshold = None
        self.policy = "contributor"
        swap_policy(self.rewriter, "contributor")

    def close(self) -> None:
        self.conn.close()

    def run(self, sql: str, threshold: int, policy: str = "contributor") -> QueryComparison:
        query = validate_query(sql)
        options = {"contributor": (2, 5, 10, 25, 50, 100, 250), "diversity": (1, 2, 3)}
        if policy not in options or threshold not in options[policy]:
            raise ValueError("Choose a supported privacy policy and threshold.")
        if self.threshold != threshold or self.policy != policy:
            self.ledger.reset("plots")
            self.threshold = threshold
        if self.policy != policy:
            swap_policy(self.rewriter, policy)
            self.policy = policy
        set_thresholds(self.conn, k=threshold if policy == "contributor" else 1,
                       d=threshold if policy == "diversity" else 1)
        cursor = self.conn.execute(sql)
        columns = [column[0] for column in cursor.description]
        raw_rows = cursor.fetchall()
        rewritten = self.rewriter.transform_query(sql)
        safe_rows = filter_suppressed(self.conn.execute(rewritten).fetchall())
        where = query.args.get("where")
        condition = where.this.sql(dialect="duckdb") if where else "TRUE"

        def group_metrics(row: tuple) -> tuple[int, int]:
            label = str(row[0])
            leaves = sorted(self.descendants.get(label) or {label})
            placeholders = ",".join("?" for _ in leaves)
            return self.conn.execute(
                f"SELECT COUNT(DISTINCT employee_id), COUNT(DISTINCT seniority) FROM compensation "
                f"WHERE department IN ({placeholders}) AND ({condition})", leaves,
            ).fetchone()

        raw_metrics = [group_metrics(row) for row in raw_rows]
        safe_metrics = [group_metrics(row) for row in safe_rows]
        raw_counts = [counts[0] for counts in raw_metrics]
        safe_counts = [counts[0] for counts in safe_metrics]
        raw_diversities = [counts[1] for counts in raw_metrics]
        safe_diversities = [counts[1] for counts in safe_metrics]
        policy_values = safe_counts if policy == "contributor" else safe_diversities
        if any(value < threshold for value in policy_values):
            raise ValueError("This query could not produce a result meeting the selected privacy policy.")
        return QueryComparison(sql, rewritten, columns, raw_rows, safe_rows, raw_counts,
                               safe_counts, threshold, policy, raw_diversities, safe_diversities)


def generate_sql(question: str, api_key: str, engine: DemoEngine) -> str:
    """Use only the key explicitly supplied by this visitor, for one model request."""
    if not api_key.strip():
        raise ValueError("Enter your OpenAI API key to ask your own question.")
    if not question.strip() or len(question) > 1000:
        raise ValueError("Enter a question of up to 1,000 characters.")
    from langchain_openai import ChatOpenAI
    from safecoarsen.agent import build_schema_context
    from langchain_core.messages import HumanMessage, SystemMessage

    departments = [row[0] for row in engine.conn.execute("SELECT DISTINCT department FROM compensation").fetchall()]
    seniority = [row[0] for row in engine.conn.execute("SELECT DISTINCT seniority FROM compensation").fetchall()]
    prompt = build_schema_context(departments, seniority)
    prompt += "\nFor this demo, generate a single SELECT grouped by compensation.department, with department as the first result column. No joins, subqueries, or window functions."
    llm = ChatOpenAI(model="gpt-4o", api_key=api_key, temperature=0, timeout=30, max_retries=1)
    response = llm.invoke([SystemMessage(content=prompt), HumanMessage(content=question)])
    if not isinstance(response.content, str):
        raise ValueError("The model did not return SQL. Try a department-level question.")
    sql = "\n".join(line for line in response.content.strip().splitlines() if not line.strip().startswith("```"))
    validate_query(sql)
    return sql
