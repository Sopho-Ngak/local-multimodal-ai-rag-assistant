from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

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
        "the provided context. Cite sources inline as [filename, p.X] when available. "
        "If the context does not contain the answer, say so clearly.",
    ),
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


def ask_rag(question: str, top_k: int = 5) -> dict:
    # 1. Hybrid search (semantic text + keyword FTS + CLIP images)
    candidates = hybrid_search(question, candidate_limit=15)

    # 2. Cross-encoder reranking
    top_chunks = rerank(question, candidates, top_k=top_k)

    if not top_chunks:
        return {"answer": "No relevant documents found in the knowledge base.", "sources": []}

    # 3. Generate grounded answer via LangChain + Ollama gemma4:e2b
    context_str = _format_context(top_chunks)
    answer = chain.invoke({
        "context": context_str,
        "question": question
        })

    return {
        "answer": answer,
        "sources": top_chunks,
    }