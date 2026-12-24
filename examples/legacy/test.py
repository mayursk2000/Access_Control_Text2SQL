import duckdb
from safecoarsen.paths import DATA_DIR
conn = duckdb.connect(str(DATA_DIR / "demo.duckdb"))
print(conn.execute("SELECT * FROM users").fetchall())
print(conn.execute("SELECT department, LIST(DISTINCT seniority) FROM compensation GROUP BY department").fetchall())