import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch


class SessionDatabase:
    def __init__(self):
        self.sessions = set()
        self.result = None
        self.table_exists = False

    def connection(self):
        return self

    def cursor(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def execute(self, query, params=None):
        query = " ".join(query.split()).upper()
        if query.startswith("SELECT TO_REGCLASS"):
            self.result = ("admin_sessions" if self.table_exists else None,)
        elif query.startswith("CREATE TABLE"):
            self.table_exists = True
        elif query.startswith("DELETE FROM ADMIN_SESSIONS WHERE EXPIRES_AT"):
            return
        elif query.startswith("INSERT INTO ADMIN_SESSIONS"):
            self.sessions.add(params[0])
        elif query.startswith("SELECT 1 FROM ADMIN_SESSIONS"):
            self.result = (1,) if params[0] in self.sessions else None
        elif query.startswith("DELETE FROM ADMIN_SESSIONS"):
            self.sessions.discard(params[0])
        else:
            raise AssertionError(f"Unexpected session query: {query}")

    def fetchone(self):
        return self.result


class AdminLoginTest(unittest.TestCase):
    def test_login_session_and_protected_actions(self):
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
        with patch.dict(os.environ, {
            "DATABASE_URL": "host=/nonexistent dbname=test",
            "ADMIN_USERNAME": "test",
            "ADMIN_PASSWORD": "test",
            "API_KEY": "test",
            "SESSION_SECRET": "test-session-secret",
        }), patch("psycopg_pool.ConnectionPool"):
            from app import db, main
            from fastapi.testclient import TestClient

        pool = MagicMock()
        cursor = pool.connection.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
        cursor.fetchall.return_value = []
        sessions = SessionDatabase()
        with patch.object(main, "pool", pool), patch.object(db, "pool", sessions), TestClient(main.app) as client:
            response = client.get("/admin", follow_redirects=False)
            self.assertEqual(response.status_code, 303)
            self.assertEqual(response.headers["location"], "/login")

            response = client.get("/login")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertIn("httponly", response.headers["set-cookie"].lower())
            self.assertIn("samesite=strict", response.headers["set-cookie"].lower())
            token = re.search(r'name="csrf_token" value="([^"]+)"', response.text).group(1)
            client.get("/login")

            response = client.post("/login", data={"username": "test", "password": "test", "csrf_token": "wrong"})
            self.assertEqual(response.status_code, 403)
            response = client.post("/login", data={"username": "test", "password": "wrong", "csrf_token": token})
            self.assertEqual(response.status_code, 401)
            self.assertIn("Incorrect username or password", response.text)

            response = client.post("/login", data={"username": "test", "password": "test", "csrf_token": token}, follow_redirects=False)
            self.assertEqual(response.status_code, 303)
            self.assertEqual(response.headers["location"], "/admin")
            response = client.get("/admin")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertIn("Admin: test", response.text)
            token = re.search(r'<meta name="csrf-token" content="([^"]+)"', response.text).group(1)

            self.assertEqual(client.delete("/admin/documents/doc-1").status_code, 403)
            self.assertEqual(client.delete(
                "/admin/documents/doc-1",
                headers={"X-CSRF-Token": token, "Origin": "https://example.com"},
            ).status_code, 403)
            with (
                tempfile.TemporaryDirectory() as upload_dir,
                patch.object(main.settings, "upload_dir", upload_dir),
                patch.object(main, "ingest_file") as ingest_file,
            ):
                response = client.post(
                    "/admin/upload",
                    headers={"X-CSRF-Token": token},
                    files={"file": ("example.txt", b"example")},
                )
                self.assertEqual(response.status_code, 200)
                ingest_file.assert_called_once_with(Path(upload_dir) / "example.txt")
            response = client.delete("/admin/documents/doc-1", headers={"X-CSRF-Token": token})
            self.assertEqual(response.status_code, 200)
            self.assertIn("No documents uploaded yet.", response.text)

            other = TestClient(main.app)
            self.addCleanup(other.close)
            other_page = other.get("/login")
            other_token = re.search(r'name="csrf_token" value="([^"]+)"', other_page.text).group(1)
            self.assertEqual(
                other.post("/login", data={"username": "test", "password": "test", "csrf_token": other_token}, follow_redirects=False).status_code,
                303,
            )

            old_cookie = client.cookies.get("rag_admin_session")
            response = client.post("/logout", data={"csrf_token": token}, follow_redirects=False)
            self.assertEqual(response.status_code, 303)
            self.assertEqual(client.get("/admin", follow_redirects=False).status_code, 303)
            self.assertEqual(other.get("/admin").status_code, 200)
            response = client.get("/admin/documents/doc-1/chunks", headers={"HX-Request": "true"}, auth=("test", "test"))
            self.assertEqual(response.status_code, 401)
            self.assertEqual(response.headers["HX-Redirect"], "/login")
            self.assertEqual(client.get("/admin", auth=("test", "test"), follow_redirects=False).status_code, 303)
            with TestClient(main.app) as replay:
                replay.cookies.set("rag_admin_session", old_cookie)
                self.assertEqual(replay.get("/admin", follow_redirects=False).status_code, 303)
                self.assertEqual(replay.get("/login", follow_redirects=False).status_code, 200)

            response = client.get("/login")
            token = re.search(r'name="csrf_token" value="([^"]+)"', response.text).group(1)
            response = client.post("/login", data={"username": "test", "password": "test", "csrf_token": token}, follow_redirects=False)
            self.assertEqual(response.status_code, 303)
            self.assertEqual(client.get("/admin").status_code, 200)


if __name__ == "__main__":
    unittest.main()
