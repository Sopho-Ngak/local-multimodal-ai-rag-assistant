from pathlib import Path
import shutil
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.auth import verify_admin
from app.config import settings
from app.db import pool
from app.ingestion.pipeline import ingest_file

app = FastAPI(title="Local Multimodal RAG Assistant")

# Serve extracted PDF images / video keyframes so the Admin UI can preview them
app.mount("/uploads", StaticFiles(directory=settings.upload_dir), name="uploads")

templates = Jinja2Templates(directory="app/templates")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/admin", response_class=HTMLResponse)
def admin_portal(request: Request, user: str = Depends(verify_admin)):
    """Renders the main Admin Upload Portal."""
    docs = _fetch_documents()
    return templates.TemplateResponse(
        request=request,
        name="admin.html",
        context={"documents": docs, "user": user},
    )


@app.post("/admin/upload", response_class=HTMLResponse)
async def upload_and_ingest(
    request: Request,
    file: UploadFile = File(...),
    user: str = Depends(verify_admin),
):
    """Saves uploaded file, runs the ingestion pipeline, returns updated table rows."""
    dest_path = Path(settings.upload_dir) / file.filename
    with dest_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        ingest_file(dest_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    docs = _fetch_documents()
    return templates.TemplateResponse(
        request=request,
        name="partials/doc_rows.html",
        context={"documents": docs},
    )


@app.get("/admin/documents/{doc_id}/chunks", response_class=HTMLResponse)
def view_document_chunks(
    request: Request,
    doc_id: str,
    user: str = Depends(verify_admin),
):
    """Inspect every chunk, its vector status, metadata, and extracted image preview."""
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT filename, file_type, chunk_count FROM documents WHERE id = %s;",
                (doc_id,),
            )
            doc = cur.fetchone()
            if not doc:
                raise HTTPException(status_code=404, detail="Document not found")

            cur.execute(
                """
                SELECT chunk_index, modality, content, asset_path, metadata,
                       (text_embedding IS NOT NULL) AS has_text_vec,
                       (clip_embedding IS NOT NULL) AS has_clip_vec
                FROM knowledge_chunks
                WHERE document_id = %s
                ORDER BY chunk_index;
                """,
                (doc_id,),
            )
            rows = cur.fetchall()

    chunks = [
        {
            "chunk_index": r[0],
            "modality": r[1],
            "content": r[2],
            # Convert disk path to URL path under /uploads
            "asset_url": "/" + r[3].replace("\\", "/") if r[3] else None,
            "metadata": r[4],
            "has_text_vec": r[5],
            "has_clip_vec": r[6],
        }
        for r in rows
    ]
    return templates.TemplateResponse(
        request=request,
        name="partials/chunks_drawer.html",
        context={"doc_name": doc[0], "chunks": chunks},
    )


@app.delete("/admin/documents/{doc_id}", response_class=HTMLResponse)
def delete_document(
    request: Request,
    doc_id: str,
    user: str = Depends(verify_admin),
):
    """Deletes a document (ON DELETE CASCADE removes all its chunks & vectors)."""
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE id = %s;", (doc_id,))
            conn.commit()

    docs = _fetch_documents()
    return templates.TemplateResponse(
        request=request,
        name="partials/doc_rows.html",
        context={"documents": docs},
    )


def _fetch_documents():
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, filename, file_type, status, chunk_count, created_at
                FROM documents
                ORDER BY created_at DESC;
                """
            )
            rows = cur.fetchall()
    return [
        {
            "id": str(r[0]),
            "filename": r[1],
            "file_type": r[2],
            "status": r[3],
            "chunk_count": r[4],
            "created_at": r[5].strftime("%Y-%m-%d %H:%M"),
        }
        for r in rows
    ]
    
from pydantic import BaseModel
from app.auth import verify_api_key
from app.agent.rag_chain import ask_rag
from app.retrieval.hybrid_search import hybrid_search


from app.agent.memory import clear_session


class ChatRequest(BaseModel):
    question: str
    session_id: str = "default"
    top_k: int = 5


@app.post("/api/chat")
async def chat_endpoint(payload: ChatRequest, _: str = Depends(verify_api_key)):
    """Full RAG endpoint with short-term session_id memory."""
    return await ask_rag(
        question=payload.question,
        session_id=payload.session_id,
        top_k=payload.top_k,
    )


@app.delete("/api/chat/{session_id}")
def reset_chat_session(session_id: str, _: str = Depends(verify_api_key)):
    """Clears short-term conversation memory for a session."""
    clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


from app.agent.mcp_client import call_mcp_tool, list_mcp_tools


class ToolCallRequest(BaseModel):
    tool_name: str
    arguments: dict = {}


@app.get("/api/mcp/tools")
async def get_mcp_tools(_: str = Depends(verify_api_key)):
    """Lists all tools currently exposed by the standalone MCP server."""
    tools = await list_mcp_tools()
    return {"tools": tools}


@app.post("/api/mcp/call")
async def invoke_mcp_tool(payload: ToolCallRequest, _: str = Depends(verify_api_key)):
    """Executes a tool on the standalone MCP server."""
    output = await call_mcp_tool(payload.tool_name, payload.arguments)
    return {"tool": payload.tool_name, "output": output}