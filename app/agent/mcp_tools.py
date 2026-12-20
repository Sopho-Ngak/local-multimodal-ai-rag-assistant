from langchain_core.tools import StructuredTool
from pydantic import Field, create_model

from app.agent.mcp_client import call_mcp_tool, list_mcp_tools

_JSON_TYPE_MAP = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "object": dict,
    "array": list,
}


def _schema_to_pydantic(name: str, input_schema: dict):
    """Dynamically builds a Pydantic model from an MCP tool's JSON input_schema."""
    properties: dict[str, dict] = input_schema.get("properties", {})
    required = set(input_schema.get("required", []))
    fields = {}

    for prop_name, prop_info in properties.items():
        py_type = _JSON_TYPE_MAP.get(prop_info.get("type", "string"), str)
        desc = prop_info.get("description", "")
        if prop_name in required:
            fields[prop_name] = (py_type, Field(..., description=desc))
        else:
            fields[prop_name] = (py_type | None, Field(default=None, description=desc))

    return create_model(f"{name}_Args", **fields)


async def load_langchain_mcp_tools() -> list[StructuredTool]:
    """Discovers tools from the standalone MCP server and wraps them for LangChain."""
    raw_tools = await list_mcp_tools()
    lc_tools: list[StructuredTool] = []

    for t in raw_tools:
        tool_name = t["name"]
        args_model = _schema_to_pydantic(tool_name, t["input_schema"])

        # Closure captures tool_name properly
        def _make_coroutine(name: str):
            async def _run(**kwargs) -> str:
                clean_args = {k: v for k, v in kwargs.items() if v is not None}
                return await call_mcp_tool(name, clean_args)

            return _run

        lc_tools.append(
            StructuredTool.from_function(
                coroutine=_make_coroutine(tool_name),
                name=tool_name,
                description=t["description"] or f"MCP tool: {tool_name}",
                args_schema=args_model,
            )
        )

    return lc_tools