from pathlib import Path
import json
import logging
import secrets
import shutil
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markdown_it import MarkdownIt
from pydantic import BaseModel, Field
from starlette.middleware.sessions import SessionMiddleware

from app.auth import (
    SESSION_MAX_AGE,
    create_admin_session,
    has_admin_session,
    revoke_admin_session,
    valid_admin_credentials,
    verify_admin,
)
from app.config import settings
from app.db import pool
from app.ingestion.pipeline import ingest_file
from app.agent.memory import clear_session, get_history
from app.agent.rag_chain import ask_rag, stream_rag
from app.auth import verify_api_key
from app.retrieval.hybrid_search import hybrid_search

app = FastAPI(title="Local Multimodal RAG Assistant")
if not settings.session_secret:
    logging.getLogger(__name__).warning(
        "SESSION_SECRET is not set; admin sessions will not survive a restart or work across workers."
    )
app.add_middleware(
    SessionMiddleware,
    secret_key=settings.session_secret or secrets.token_urlsafe(32),
    session_cookie="rag_admin_session",
    same_site="strict",
    https_only=settings.session_https_only,
    max_age=SESSION_MAX_AGE,
)

# Serve extracted PDF images / video keyframes so the Admin UI can preview them
app.mount("/uploads", StaticFiles(directory=settings.upload_dir), name="uploads")
app.mount("/static", StaticFiles(directory="app/static"), name="static")

templates = Jinja2Templates(directory="app/templates")
markdown = MarkdownIt("commonmark", {"html": False})
markdown.disable("image")


@app.middleware("http")
async def prevent_admin_caching(request: Request, call_next):
    response = await call_next(request)
    if request.url.path in ("/admin", "/login", "/logout") or request.url.path.startswith("/admin/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    if has_admin_session(request):
        return RedirectResponse("/admin", status_code=303)
    request.session.pop("admin", None)
    request.session.pop("session_id", None)
    request.session.setdefault("csrf_token", secrets.token_urlsafe(32))
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={"csrf_token": request.session["csrf_token"]},
    )


@app.post("/login", response_class=HTMLResponse)
def login(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    csrf_token: str = Form(...),
):
    origin = request.headers.get("origin")
    if origin:
        parsed = urlsplit(origin)
        if (parsed.scheme, parsed.netloc) != (request.url.scheme, request.url.netloc):
            raise HTTPException(status_code=403, detail="Invalid request origin")
    expected = request.session.get("csrf_token", "")
    if not expected or not secrets.compare_digest(csrf_token.encode(), expected.encode()):
        raise HTTPException(status_code=403, detail="Invalid CSRF token")
    if not valid_admin_credentials(username, password):
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={"csrf_token": expected, "error": "Incorrect username or password."},
            status_code=401,
        )
    session_id = create_admin_session()
    request.session.clear()
    request.session.update(admin=username, session_id=session_id, csrf_token=secrets.token_urlsafe(32))
    return RedirectResponse("/admin", status_code=303)


@app.post("/logout")
def logout(request: Request, _: str = Depends(verify_admin)):
    revoke_admin_session(request.session["session_id"])
    request.session.clear()
    return RedirectResponse("/login", status_code=303)


@app.get("/admin", response_class=HTMLResponse)
def admin_portal(request: Request, user: str = Depends(verify_admin)):
    """Renders the main Admin Upload Portal."""
    docs = _fetch_documents()
    return templates.TemplateResponse(
        request=request,
        name="admin.html",
        context={"documents": docs, "user": user, "csrf_token": request.session.get("csrf_token", "")},
    )


@app.get("/admin/chat", response_class=HTMLResponse)
def admin_chat(request: Request, user: str = Depends(verify_admin)):
    chat_id = request.session.setdefault("chat_id", secrets.token_urlsafe(32))
    history = get_history(chat_id, limit=50)
    messages = [
        {
            "role": role,
            "content": markdown.render(content) if role == "assistant" else content,
        }
        for role, content in history
        if role in ("user", "assistant")
    ]
    return templates.TemplateResponse(
        request=request,
        name="chat.html",
        context={
            "user": user,
            "csrf_token": request.session["csrf_token"],
            "messages": messages,
        },
    )


class AdminChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


@app.post("/admin/chat/messages")
async def admin_chat_message(
    payload: AdminChatRequest,
    request: Request,
    _: str = Depends(verify_admin),
):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Please enter a question.")
    chat_id = request.session.get("chat_id")
    if not chat_id:
        raise HTTPException(status_code=409, detail="Reload the chat page before sending a message.")

    async def events():
        try:
            async for event in stream_rag(question, session_id=chat_id):
                if event["type"] == "done":
                    event["answer_html"] = markdown.render(event["answer"])
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception:
            logging.getLogger(__name__).exception("Admin assistant stream failed")
            yield 'data: {"type":"error","message":"The assistant could not complete its answer. Check the assistant services and try again."}\n\n'

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"X-Accel-Buffering": "no"},
    )


@app.post("/admin/chat/new")
def new_admin_chat(request: Request, _: str = Depends(verify_admin)):
    request.session["chat_id"] = secrets.token_urlsafe(32)
    return {"status": "started"}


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