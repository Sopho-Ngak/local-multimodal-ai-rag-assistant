from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama

from app.agent.mcp_tools import load_langchain_mcp_tools
from app.agent.memory import get_history, save_message
from app.config import settings
from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.reranker import rerank
from app.retrieval.media import fetch_attached_media

base_llm = ChatOllama(
    model=settings.ollama_llm_model,
    base_url=settings.ollama_base_url,
    temperature=0.2,
)

SYSTEM_PROMPT = (
    "You are a precise, helpful AI assistant with access to both a local knowledge base "
    "and external MCP tools. "
    "For questions about documents, answer using the provided Context and cite sources "
    "inline as [filename, p.X] when available. "
    "For calculations, database stats, or tool-specific requests, call the appropriate tool. "
    "If user use greeting words like 'hello' or 'hi', or introduces themselves, respond appropriately. "
    "If user ask what you can help with, respond with your capabilities."
    "If user ask who are you, respond with your identity as an AI assistant your name is Sopho, you are here to help them with their queries and answer from the internal knowledge base you have access to. "
    "If neither the context nor the tools can answer the question, say Sorry, I don't have enough information to answer this question."
)


def _format_context(chunks: list[dict]) -> str:
    blocks = []
    for c in chunks:
        page = c["metadata"].get("page")
        loc = f", p.{page}" if page else ""
        header = f"[{c['filename']}{loc} | {c['modality']}]"
        blocks.append(f"{header}\n{c['content']}")
    return "\n\n---\n\n".join(blocks)


def _to_langchain_messages(history: list[tuple[str, str]]):
    messages = []
    for role, content in history:
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


async def ask_rag(question: str, session_id: str = "default", top_k: int = 5) -> dict:
    # 1. Load short-term memory
    chat_history = _to_langchain_messages(get_history(session_id, limit=6))

    # 2. Hybrid search + Cross-encoder reranking
    candidates = hybrid_search(question, candidate_limit=15)
    top_chunks = rerank(question, candidates, top_k=top_k)
    media = fetch_attached_media(top_chunks, max_items=6) if top_chunks else []
    context_str = _format_context(top_chunks) if top_chunks else "No matching documents found."

    # 3. Discover MCP tools dynamically and bind to Ollama
    mcp_tools = await load_langchain_mcp_tools()
    tool_map = {t.name: t for t in mcp_tools}
    llm_with_tools = base_llm.bind_tools(mcp_tools) if mcp_tools else base_llm

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *chat_history,
        HumanMessage(content=f"Context:\n{context_str}\n\nQuestion: {question}"),
    ]

    # 4. First LLM call (may answer directly OR emit tool_calls)
    ai_response = await llm_with_tools.ainvoke(messages)
    tools_used: list[dict] = []

    if ai_response.tool_calls:
        messages.append(ai_response)

        for tc in ai_response.tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            tool_id = tc["id"]

            if tool_name in tool_map:
                tool_output = await tool_map[tool_name].ainvoke(tool_args)
            else:
                tool_output = f"Unknown tool: {tool_name}"

            tools_used.append({
                "tool": tool_name,
                "arguments": tool_args,
                "output": tool_output,
            })
            messages.append(ToolMessage(content=str(tool_output), tool_call_id=tool_id))

        # 5. Final LLM synthesis using the tool outputs
        final_response = await llm_with_tools.ainvoke(messages)
        answer = final_response.content
    else:
        answer = ai_response.content

    # 6. Persist turn in PostgreSQL
    save_message(session_id, "user", question)
    save_message(session_id, "assistant", answer)

    return {
        "session_id": session_id,
        "answer": answer,
        "media": media,
        "tools_used": tools_used,
        "sources": top_chunks
    }