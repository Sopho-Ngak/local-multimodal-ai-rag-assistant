import ast
import operator
import os
import psycopg
from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
mcp = MCPServer("local-rag-tools")

# Safe math operators for the calculator tool
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("Unsupported expression")


@mcp.tool()
def calculate(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression (e.g., '25 * 4 + 10')."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
        return str(result)
    except Exception as e:
        return f"Calculation error: {e}"


@mcp.tool()
def get_kb_stats() -> dict:
    """Return counts of indexed documents and chunks grouped by modality from PostgreSQL."""
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents WHERE status = 'indexed';")
            doc_count = cur.fetchone()[0]

            cur.execute(
                """
                SELECT modality, COUNT(*)
                FROM knowledge_chunks
                GROUP BY modality
                ORDER BY modality;
                """
            )
            by_modality = {row[0]: row[1] for row in cur.fetchall()}

    return {
        "indexed_documents": doc_count,
        "chunks_by_modality": by_modality,
        "total_chunks": sum(by_modality.values()),
    }


@mcp.tool()
def get_system_info() -> dict:
    """Return basic system information."""
    import platform
    return {
        "system": platform.system(),
        "node": platform.node(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    
import json

@mcp.tool()
def get_current_datetime() -> dict:
    """Return the current date and time in UTC+2."""
    from datetime import datetime
    now = datetime.now()
    return {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
    }

if __name__ == "__main__":
    # Runs as an independent HTTP/SSE server on port 8001
    mcp.run(transport="sse", host="0.0.0.0", port=8001)