from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient


class AdminTemplatesTest(unittest.TestCase):
    def test_admin_routes_render_templates(self):
        if __name__ != "__main__":
            result = subprocess.run(
                [sys.executable, __file__],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        with patch.dict(
            os.environ,
            {
                "DATABASE_URL": "host=/nonexistent dbname=test",
                "ADMIN_USERNAME": "test",
                "ADMIN_PASSWORD": "test",
                "API_KEY": "test",
            },
        ):
            with patch("psycopg_pool.ConnectionPool"):
                from app import main

        cursor = MagicMock()
        cursor.fetchone.return_value = ("example.txt", "txt", 1)
        document = ("doc-1", "example.txt", "txt", "indexed", 1, datetime(2026, 1, 1))
        cursor.fetchall.side_effect = [
            [document],
            [document],
            [(0, "text", "Example chunk", None, {}, True, False)],
            [],
        ]
        pool = MagicMock()
        pool.connection.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value = cursor
        main.app.dependency_overrides[main.verify_admin] = lambda: "test-admin"
        self.addCleanup(main.app.dependency_overrides.clear)

        with tempfile.TemporaryDirectory() as upload_dir:
            with (
                patch.object(main, "pool", pool),
                patch.object(main, "ingest_file") as ingest_file,
                patch.object(main.settings, "upload_dir", upload_dir),
                TestClient(main.app) as client,
            ):
                response = client.get("/admin")
                self.assertEqual(response.status_code, 200)
                self.assertIn("Admin: test-admin", response.text)
                self.assertIn("example.txt", response.text)

                response = client.post(
                    "/admin/upload", files={"file": ("example.txt", b"example")}
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn("example.txt", response.text)
                ingest_file.assert_called_once_with(Path(upload_dir) / "example.txt")

                response = client.get("/admin/documents/doc-1/chunks")
                self.assertEqual(response.status_code, 200)
                self.assertIn("Chunks for: example.txt", response.text)
                self.assertIn("Example chunk", response.text)

                response = client.delete("/admin/documents/doc-1")
                self.assertEqual(response.status_code, 200)
                self.assertIn("No documents uploaded yet.", response.text)


if __name__ == "__main__":
    unittest.main()
