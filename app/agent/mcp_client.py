from mcp import ClientSession
from mcp.client.sse import sse_client

MCP_SERVER_URL = "http://localhost:8001/sse"


async def list_mcp_tools() -> list[dict]:
    """Fetches the list of tools exposed by the standalone MCP server."""
    async with sse_client(MCP_SERVER_URL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.list_tools()
            return [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.input_schema,
                }
                for t in result.tools
            ]


async def call_mcp_tool(tool_name: str, arguments: dict) -> str:
    """Invokes a tool on the standalone MCP server and returns its text result."""
    async with sse_client(MCP_SERVER_URL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            return "\n".join(
                block.text for block in result.content if hasattr(block, "text")
            )