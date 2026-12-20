from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama

from app.agent.memory import get_history, save_message
from app.config import settings
from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.reranker import rerank

llm = ChatOllama(
    model=settings.ollama_llm_model,
    base_url=settings.ollama_base_url,
    temperature=0.2,
)

RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a precise, helpful AI assistant. Answer the user's question using ONLY "
        "the provided context and conversation history. Cite sources inline as "
        "[filename, p.X] when available. If the context does not contain the answer, "
        "say so clearly.",
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    (
        "human",
        "Context:\n{context}\n\nQuestion: {question}",
    ),
])

chain = RAG_PROMPT | llm | StrOutputParser()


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


def ask_rag(question: str, session_id: str = "default", top_k: int = 5) -> dict:
    # 1. Load recent conversation history for this session
    raw_history = get_history(session_id, limit=6)
    chat_history = _to_langchain_messages(raw_history)

    # 2. Hybrid search + Cross-encoder reranking
    candidates = hybrid_search(question, candidate_limit=15)
    top_chunks = rerank(question, candidates, top_k=top_k)

    if not top_chunks:
        answer = "No relevant documents found in the knowledge base."
    else:
        context_str = _format_context(top_chunks)
        answer = chain.invoke({
            "chat_history": chat_history,
            "context": context_str,
            "question": question,
        })

    # 3. Persist this turn in PostgreSQL
    save_message(session_id, "user", question)
    save_message(session_id, "assistant", answer)

    return {
        "session_id": session_id,
        "answer": answer,
        "sources": top_chunks,
    }