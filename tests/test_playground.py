"""Public demo behavior, query restrictions, and visitor-key handling."""

import os
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from safecoarsen.paths import DATA_DIR
from safecoarsen.playground import DemoEngine, SAMPLES, generate_sql, validate_query


class PlaygroundTests(unittest.TestCase):
    def setUp(self):
        self.engine = DemoEngine(DATA_DIR / "demo_huge.duckdb")

    def tearDown(self):
        self.engine.close()

    def test_samples_meet_the_selected_threshold(self):
        for sql in SAMPLES.values():
            with self.subTest(sql=sql):
                result = self.engine.run(sql, 25)
                self.assertGreater(result.small_groups, 0)
                self.assertTrue(result.safe_rows)
                self.assertTrue(all(count >= 25 for count in result.safe_counts))

    def test_unsupported_queries_are_rejected(self):
        for sql in (
            "DROP TABLE compensation",
            "SELECT * FROM compensation",
            "SELECT department, AVG(salary) FROM compensation GROUP BY department; SELECT 1",
            "SELECT department, AVG(salary) FROM read_csv('/tmp/data.csv') GROUP BY department",
            "SELECT department, AVG(salary) FROM compensation GROUP BY department UNION SELECT 'x', 1",
        ):
            with self.subTest(sql=sql), self.assertRaises(ValueError):
                validate_query(sql)

    def test_host_key_is_never_a_fallback(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "host-placeholder"}):
            with self.assertRaises(ValueError):
                generate_sql("Average salary by department?", "", self.engine)

    def test_visitor_key_is_used_for_one_generation_request(self):
        with patch("langchain_openai.ChatOpenAI") as model:
            model.return_value.invoke.return_value = AIMessage(content=next(iter(SAMPLES.values())))
            sql = generate_sql("Average salary by department?", "visitor-placeholder", self.engine)
            self.assertEqual(model.call_args.kwargs["api_key"], "visitor-placeholder")
            model.return_value.invoke.assert_called_once()
            validate_query(sql)

    def test_demo_database_cannot_read_external_files(self):
        with self.assertRaises(Exception):
            self.engine.conn.execute("SELECT * FROM read_csv('/tmp/unavailable.csv')")


if __name__ == "__main__":
    unittest.main()
