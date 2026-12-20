import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import AsyncMock, patch

from test_admin_login import SessionDatabase


class AdminChatTest(unittest.TestCase):
    def test_streamed_chat_sources_tools_and_session_isolation(self):
        if __name__ != "__main__":
            result = subprocess.run(
                [sys.executable, __file__],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                timeout=90,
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
            from app.agent import rag_chain
            from fastapi.testclient import TestClient
            from langchain_core.messages import AIMessageChunk

        class Model:
            mode = "answer"

            def __init__(self):
                self.calls = []

            def bind_tools(self, tools):
                return self

            async def astream(self, messages):
                self.calls.append(messages[:])
                if self.mode == "tool" and len(self.calls) == 1:
                    yield AIMessageChunk(content="Let me check.")
                    yield AIMessageChunk(content="", tool_call_chunks=[
                        {"name": "calculate", "args": '{"x":', "id": "call-1", "index": 0, "type": "tool_call_chunk"},
                    ])
                    yield AIMessageChunk(content="", tool_call_chunks=[
                        {"name": None, "args": "3}", "id": None, "index": 0, "type": "tool_call_chunk"},
                    ])
                elif self.mode == "error":
                    yield AIMessageChunk(content="Partial")
                    raise RuntimeError("model unavailable")
                elif self.mode == "empty":
                    yield AIMessageChunk(content="")
                else:
                    yield AIMessageChunk(content="**Found** ")
                    yield AIMessageChunk(content="<script>bad()</script> [example.pdf, p.2]")

        class Tool:
            name = "calculate"

            def __init__(self):
                self.calls = []

            async def ainvoke(self, arguments):
                self.calls.append(arguments)
                return "3"

        history = {}
        def get_history(session_id, limit=6):
            return history.get(session_id, [])[-limit:]

        def save_message(session_id, role, content):
            history.setdefault(session_id, []).append((role, content))

        def events(response):
            return [json.loads(frame[6:]) for frame in response.text.strip().split("\n\n")]

        source = {
            "filename": "example.pdf",
            "modality": "text",
            "content": "The uploaded document explains retrieval.",
            "metadata": {"page": 2},
        }
        model = Model()
        tool = Tool()
        tools = AsyncMock(return_value=[])
        sessions = SessionDatabase()
        with (
            patch.object(db, "pool", sessions),
            patch.object(main, "get_history", side_effect=get_history),
            patch.object(rag_chain, "get_history", side_effect=get_history),
            patch.object(rag_chain, "save_message", side_effect=save_message),
            patch.object(rag_chain, "hybrid_search", return_value=[source]),
            patch.object(rag_chain, "rerank", return_value=[source]),
            patch.object(rag_chain, "fetch_attached_media", return_value=[]),
            patch.object(rag_chain, "load_langchain_mcp_tools", tools),
            patch.object(rag_chain, "base_llm", model),
            TestClient(main.app) as client,
        ):
            self.assertEqual(client.get("/admin/chat", follow_redirects=False).status_code, 303)
            self.assertEqual(client.post("/admin/chat/messages", json={"question": "Hi"}, follow_redirects=False).status_code, 303)

            page = client.get("/login")
            token = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
            client.post("/login", data={"username": "test", "password": "test", "csrf_token": token})
            page = client.get("/admin/chat")
            self.assertEqual(page.status_code, 200)
            self.assertIn("What would you like", page.text)
            token = re.search(r'<meta name="csrf-token" content="([^"]+)"', page.text).group(1)
            self.assertEqual(client.post("/admin/chat/messages", json={"question": "Hi"}).status_code, 403)
            self.assertEqual(client.post("/admin/chat/messages", headers={"X-CSRF-Token": token}, json={"question": "  "}).status_code, 422)

            response = client.post("/admin/chat/messages", headers={"X-CSRF-Token": token}, json={"question": "What is in the document?"})
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
            received = events(response)
            self.assertEqual([e["text"] for e in received if e["type"] == "delta"], ["**Found** ", "<script>bad()</script> [example.pdf, p.2]"])
            result = received[-1]
            self.assertEqual(result["type"], "done")
            self.assertEqual(result["sources"], [source])
            self.assertIn("<strong>Found</strong>", result["answer_html"])
            self.assertNotIn("<script>", result["answer_html"])
            self.assertIn(source["content"], model.calls[0][-1].content)
            self.assertIn("What is in the document?", client.get("/admin/chat").text)

            self.assertEqual(client.post("/admin/chat/new", headers={"X-CSRF-Token": token}).status_code, 200)
            self.assertNotIn("What is in the document?", client.get("/admin/chat").text)

            model.mode = "tool"
            model.calls.clear()
            tools.return_value = [tool]
            response = client.post("/admin/chat/messages", headers={"X-CSRF-Token": token}, json={"question": "Calculate"})
            received = events(response)
            self.assertIn("reset", [event["type"] for event in received])
            self.assertEqual(tool.calls, [{"x": 3}])
            self.assertEqual(received[-1]["tools_used"], ["calculate"])
            self.assertEqual(model.calls[1][-1].content, "3")
            self.assertEqual(list(history.values())[-1][-1][1], "**Found** <script>bad()</script> [example.pdf, p.2]")

            model.mode = "error"
            with self.assertLogs("app.main", level="ERROR"):
                response = client.post("/admin/chat/messages", headers={"X-CSRF-Token": token}, json={"question": "Fail"})
            received = events(response)
            self.assertEqual(received[-1]["type"], "error")
            self.assertNotIn("done", [event["type"] for event in received])
            self.assertNotIn(("user", "Fail"), list(history.values())[-1])

            model.mode = "empty"
            with self.assertLogs("app.main", level="ERROR"):
                response = client.post("/admin/chat/messages", headers={"X-CSRF-Token": token}, json={"question": "Empty"})
            self.assertEqual(events(response)[-1]["type"], "error")
            self.assertNotIn(("user", "Empty"), list(history.values())[-1])


if __name__ == "__main__":
    unittest.main()
