import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import AsyncMock, patch


class ChatEndpointTest(unittest.TestCase):
    def test_chat_returns_rag_response(self):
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
        ), patch("psycopg_pool.ConnectionPool"):
            from app import main
            from app.agent import rag_chain
            from fastapi.testclient import TestClient
            from langchain_core.messages import AIMessage

        chunk = {
            "filename": "example.txt",
            "modality": "text",
            "content": "Example context",
            "metadata": {},
        }
        with (
            patch.object(rag_chain, "get_history", return_value=[]),
            patch.object(rag_chain, "save_message"),
            patch.object(rag_chain, "hybrid_search", return_value=[chunk]),
            patch.object(rag_chain, "rerank", return_value=[chunk]),
            patch.object(rag_chain, "load_langchain_mcp_tools", new_callable=AsyncMock, return_value=[]),
            patch.object(type(rag_chain.base_llm), "ainvoke", new_callable=AsyncMock, return_value=AIMessage(content="Example answer")),
            TestClient(main.app) as client,
        ):
            response = client.post(
                "/api/chat",
                headers={"X-API-Key": "test"},
                json={"question": "Example question", "session_id": "session-1", "top_k": 1},
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {
                "session_id": "session-1",
                "answer": "Example answer",
                "media": [],
                "tools_used": [],
                "sources": [chunk],
            })


if __name__ == "__main__":
    unittest.main()
