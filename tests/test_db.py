import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class PoolShutdownTest(unittest.TestCase):
    def test_pool_closes_on_interpreter_exit(self):
        script = """
import atexit
import sys
import types

pgvector = types.ModuleType("pgvector")
pgvector_psycopg = types.ModuleType("pgvector.psycopg")
pgvector_psycopg.register_vector = lambda conn: None
sys.modules["pgvector"] = pgvector
sys.modules["pgvector.psycopg"] = pgvector_psycopg

def report_pool_state():
    print("pool closed:", pool.closed)

atexit.register(report_pool_state)
from app.db import pool
print("pool open:", not pool.closed)
"""
        with tempfile.TemporaryDirectory() as directory:
            env = os.environ.copy()
            env.update(
                PYTHONPATH=str(ROOT),
                DATABASE_URL="host=/nonexistent dbname=test connect_timeout=1",
                UPLOAD_DIR=directory,
            )
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=directory,
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("pool open: True", result.stdout)
        self.assertIn("pool closed: True", result.stdout)
        self.assertNotIn("PythonFinalizationError", result.stderr)
        self.assertNotIn("Exception ignored", result.stderr)


if __name__ == "__main__":
    unittest.main()
