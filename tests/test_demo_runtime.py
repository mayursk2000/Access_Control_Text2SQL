"""Verify public-demo visitors cannot change each other's database state."""

import hashlib
import unittest

from safecoarsen.demo_runtime import create_demo_connection
from safecoarsen.paths import DATA_DIR
from safecoarsen.visualization import REF_SQL, open_session, set_thresholds, swap_policy


class DemoIsolationTests(unittest.TestCase):
    def test_visitors_have_independent_thresholds_and_ledgers(self):
        source = DATA_DIR / "demo_huge.duckdb"
        original_hash = hashlib.sha256(source.read_bytes()).digest()
        first = create_demo_connection(source)
        second = create_demo_connection(source)
        try:
            _, first_rewriter, first_ledger = open_session(str(source), connection=first)
            _, second_rewriter, second_ledger = open_session(str(source), connection=second)
            self.assertIsNot(first_ledger, second_ledger)
            for conn, rewriter, threshold in (
                (first, first_rewriter, 25),
                (second, second_rewriter, 250),
            ):
                swap_policy(rewriter, "contributor")
                set_thresholds(conn, k=threshold, d=1)
                rewritten = rewriter.transform_query(REF_SQL)
                self.assertTrue(conn.execute(rewritten).fetchall())

            self.assertEqual(first.execute("SELECT k_threshold FROM users").fetchone()[0], 25)
            self.assertEqual(second.execute("SELECT k_threshold FROM users").fetchone()[0], 250)
        finally:
            first.close()
            second.close()
        self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), original_hash)


if __name__ == "__main__":
    unittest.main()
