import duckdb
conn = duckdb.connect("demo.duckdb")
print(conn.execute("SELECT * FROM users").fetchall())
print(conn.execute("SELECT department, LIST(DISTINCT seniority) FROM compensation GROUP BY department").fetchall())