# Local Multimodal RAG Assistant with Ollama, pgvector & MCP

A fully **locally hosted, privacy-first multimodal AI assistant** built with **Ollama**, **PostgreSQL (`pgvector`)**, **CLIP**, **FastAPI**, **LangChain**, and a standalone **Model Context Protocol (MCP)** tool server.

Admins can continuously ingest `.txt`, `.md`, `.pdf` (including embedded images), standalone images, videos, and audio through an internal web portal, automatically chunking, generating dual embeddings, indexing for hybrid search, and serving grounded, media-rich answers with automatic tool calling via a FastAPI REST API.

---

## Screenshots & Demo

### Login Page
![login page](app/docs/images/login.png)

### Internal Admin Portal (Upload, Inspect Chunks & Manage Knowledge Base)

![Admin Portal Screenshot](app/docs/images/knowledg_base_main_page.png)

### Chunk Inspector (Dual Embeddings & Extracted Visual Assets)
![Chunk Inspector Screenshot](app/docs/images/knowledg_base_main_inspect.png)

### AI Assistant Chat from the Admin Panel
![AI assistant chat](app/docs/images/explore%20AI%20chat.png)

---

## Key Features & What This Project Covers

- **100% Local LLM & Embeddings:** Runs `gemma4:e2b` for reasoning/generation and `nomic-embed-text` (768-dim) for text embeddings natively via Ollama. No external API keys or data leaving the machine.
- **Native Multimodal Embeddings (Dual Vector Columns):** Stores **text vectors** (`vector(768)` from Ollama) and **visual vectors** (`vector(512)` from local `CLIP ViT-B/32`) side-by-side in PostgreSQL `pgvector`.
- **Multimodal Ingestion Pipeline:**
  - `.txt` / `.md`: Recursive overlapping text chunking with metadata preservation.
  - `.pdf`: Extracts page text **and** embedded images (linked by document and page).
  - Images (`.png`, `.jpg`, `.jpeg`, `.webp`): Stored and embedded natively via CLIP.
  - Video (`.mp4`, `.mov`, `.avi`, `.mkv`): Extracts keyframes at configurable intervals via OpenCV and links them back to the playable video timestamp (`#t=sec`).
  - Audio (`.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac`): Stored and returned as playable audio media.
- **Hybrid Search & Large-Collection Indexing:**
  - **HNSW indexes** on both `text_embedding` and `clip_embedding` for fast approximate nearest neighbor search.
  - **GIN index** on an auto-generated `tsvector` column for PostgreSQL full-text keyword search.
  - **Reciprocal Rank Fusion (RRF)** combining semantic text search, keyword search, and CLIP visual search.
- **Cross-Encoder Reranking:** Refines RRF candidates with a local `cross-encoder/ms-marco-MiniLM-L-6-v2` model before passing top chunks to the LLM.
- **Media-Rich RAG Responses:** Returns a dedicated `media` array alongside citations so frontend apps can render inline `<img>`, `<video>` (seeking to the exact timestamp), and `<audio>` players.
- **Admin Assistant:** Test uploaded knowledge in a session-protected chat with streamed answers, retrieved excerpts, and media previews.
- **Persistent Short-Term Memory:** Tracks conversation context per `session_id` in PostgreSQL.
- **Standalone MCP Microservice & Automatic Tool Calling:**
  - Independent MCP server (`mcp-server/`) running over HTTP/SSE exposing live tools (`get_kb_stats`, `calculate`).
  - FastAPI MCP client dynamically discovers tools and binds them to `gemma4:e2b` via LangChain—the assistant autonomously decides when to query RAG, invoke an MCP tool, or both.
- **API & Auth:** FastAPI backend protected by `X-API-Key` for external frontend integrations and a login session for the internal Admin Portal.

---

## Architecture

```mermaid
flowchart TB
    Admin([Admin User])
    ClientApp([External Frontend Apps])

    subgraph Interface["1. Interface & API Layer"]
        Portal["Internal Admin Portal<br/>(FastAPI + HTMX)"]
        API["FastAPI REST API<br/>(/api/chat, /api/mcp/*)"]
    end

    subgraph Ingestion["2. Multimodal Ingestion Pipeline"]
        Parser["Parsers<br/>(.txt, PDF + Images, Video, Audio)"]
        Chunker["Recursive Text Splitter<br/>(+ Metadata)"]
        Embedder["Dual Embedders<br/>Ollama (768d) + CLIP (512d)"]
    end

    subgraph Storage["3. Data & Memory Layer (PostgreSQL)"]
        PGVec[("PostgreSQL + pgvector<br/>HNSW Indexes + GIN Full-Text")]
        MemoryDB[("PostgreSQL<br/>session_id Chat History")]
    end

    subgraph Orchestration["4. RAG & Agent Layer (LangChain)"]
        Hybrid["Hybrid Search + RRF"]
        Reranker["Cross-Encoder Reranker"]
        Agent["LangChain + Automatic Tool Calling"]
        MCPClient["MCP Client (SSE)"]
    end

    subgraph Services["5. Local Compute & Microservices"]
        OllamaLLM["Ollama Server<br/>(gemma4:e2b & nomic-embed-text)"]
        MCPServer["Standalone MCP Server<br/>(Separate Codebase)"]
    end

    Admin -->|Upload / Delete / Inspect / Chat| Portal
    Portal --> Parser --> Chunker --> Embedder --> PGVec
    Portal -->|Stream answers| Agent
    Portal <--> MemoryDB

    ClientApp -->|POST /api/chat| API
    API <--> MemoryDB
    API --> Agent
    Agent --> Hybrid <--> PGVec
    Hybrid --> Reranker --> Agent
    Agent <--> OllamaLLM
    Agent <--> MCPClient <-->|SSE| MCPServer
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| **LLM & Text Embeddings** | Ollama (`gemma4:e2b`, `nomic-embed-text`) |
| **Visual Embeddings** | Hugging Face `transformers` (`openai/clip-vit-base-patch32`) |
| **Vector & Relational DB** | PostgreSQL + `pgvector` (HNSW + GIN FTS) |
| **Orchestration & Reranking** | LangChain, `sentence-transformers` (`ms-marco-MiniLM-L-6-v2`) |
| **Tool Protocol** | Model Context Protocol (`mcp` / `FastMCP` over SSE) |
| **Backend & Admin UI** | FastAPI, Uvicorn, Jinja2, HTMX, Tailwind CSS |
| **Media Processing** | PyMuPDF (`fitz`), OpenCV, Pillow |

---

## Project Structure

```text
local-multimodal-ai-rag-assistant/
├── requirements.txt
├── sql/
│   └── init_db.sql                     # Database schema and indexes
├── app/
│   ├── main.py                         # FastAPI routes (API + Admin UI)
│   ├── config.py                       # Pydantic settings
│   ├── auth.py                         # Admin sessions & X-API-Key verification
│   ├── db.py                           # psycopg connection pool with pgvector
│   ├── ingestion/                      # Multimodal parsing, chunking, dual embeddings
│   ├── retrieval/                      # Hybrid search, reranker, media fetcher
│   ├── agent/                          # Memory, MCP client/tool bridge, RAG chain
│   ├── static/                         # Portal and chat styles and scripts
│   └── templates/                      # Admin portal, assistant, and chunk inspector
├── uploads/                            # Uploaded raw files & extracted assets
└── mcp-server/                         # Standalone MCP microservice
    ├── requirements.txt
    └── server.py                       # MCP server exposing external tools
```

---

## Prerequisites

- **Python 3.10+**
- **PostgreSQL 15+** with the **`pgvector`** extension installed
- **Ollama** installed and running locally with:
  ```bash
  ollama pull gemma4:e2b
  ollama pull nomic-embed-text:latest
  ```

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Sopho-Ngak/local-multimodal-ai-rag-assistant.git
cd local-multimodal-ai-rag-assistant
```

### 2. Set Up PostgreSQL & `pgvector`

Create the database and apply the schema:

```bash
createdb -U postgres rag_db
psql -U postgres -d rag_db -f sql/init_db.sql
```

### 3. Configure & Run the FastAPI RAG App

```bash
python -m venv .venv

# Linux / macOS / WSL
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\activate

pip install -r requirements.txt
```

Create a `.env` file in the repository root:

```env
DATABASE_URL=postgresql://postgres:YOUR_PASSWORD@localhost:5432/rag_db
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_LLM_MODEL=gemma4:e2b
OLLAMA_EMBED_MODEL=nomic-embed-text:latest
CLIP_MODEL_NAME=openai/clip-vit-base-patch32
UPLOAD_DIR=uploads
CHUNK_SIZE=800
CHUNK_OVERLAP=150

ADMIN_USERNAME=admin
ADMIN_PASSWORD=change_me_strong_password
API_KEY=dev-secret-api-key-123
SESSION_SECRET=replace_with_a_random_secret
# Set to true when serving over HTTPS.
SESSION_HTTPS_ONLY=false
```

Generate `SESSION_SECRET` with `python -c "import secrets; print(secrets.token_urlsafe(32))"`
and keep it private. Without it, sessions are invalidated on restart and do not
work across multiple workers. Set `SESSION_HTTPS_ONLY=true` when the portal is
served over HTTPS; use HTTPS whenever the portal is accessed over a network.
The admin portal requires an eight-hour login session; HTTP Basic authentication
is no longer accepted for admin routes. Sessions are stored in PostgreSQL and
revoked on sign-out. The app creates the `admin_sessions` table on first login;
the database user needs permission to create it, or an administrator can create
it in advance using the table definition in `sql/init_db.sql`.

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

- **Admin Portal:** `http://localhost:8000/admin`
- **Admin Assistant:** `http://localhost:8000/admin/chat` (sign in first)
- **API Docs (Swagger UI):** `http://localhost:8000/docs`

### Using the Admin Assistant

1. Sign in, upload and index a document in **Knowledge library**, then select **Ask Sopho**.
2. Ask a question about the document. The answer streams as it is generated; expand a retrieved source to inspect its excerpt. Available image, video, and audio attachments appear with the answer.
3. Use **New conversation** to start a separate chat. This does not delete previous messages from the database.

The assistant uses the last six messages as context. Reloading the page during
the same login session restores up to 50 text messages, but not their retrieved
excerpts or media previews. Check the retrieved context: answers can be inaccurate.

### 4. Start the Standalone MCP Server

Open a second terminal at the repository root, activate the same virtual environment,
and start the server:

```bash
source .venv/bin/activate
cd mcp-server
pip install -r requirements.txt
export DATABASE_URL="postgresql://postgres:YOUR_PASSWORD@localhost:5432/rag_db"
python server.py
```

On Windows PowerShell, activate with `.venv\Scripts\activate` and set the database
URL with `$env:DATABASE_URL = "postgresql://postgres:YOUR_PASSWORD@localhost:5432/rag_db"`.

The MCP server runs independently on `http://localhost:8001/sse`. Both the admin
assistant and `/api/chat` discover tools from this endpoint for every question, so
the service must be running and reachable even for document-only questions. The
client currently uses this fixed localhost address. The server listens on all
interfaces; restrict network access to port 8001 when running on a shared host.

If chat reports a service error or the application logs show an MCP connection
timeout, check that the MCP process is running and accessible from the FastAPI
process, then retry. To verify tool discovery, use the configured API key:

```bash
curl --fail --max-time 15 "http://localhost:8000/api/mcp/tools" \
  -H "X-API-Key: YOUR_API_KEY"
```

---

## API Usage Examples

### Chat with RAG + Memory + Automatic MCP Tool Calling + Attached Media

```bash
curl -s -X POST "http://localhost:8000/api/chat" \
  -H "X-API-Key: dev-secret-api-key-123" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "demo-session",
    "question": "What are the advantages of RAG over traditional LLMs?",
    "top_k": 5
  }' | python3 -m json.tool
```

**Sample Response:**

```json
{
  "session_id": "demo-session",
  "answer": "RAG combines internal model parameters with retrieved external knowledge [Explainx.ai_RAG.pdf, p.6]...",
  "media": [
    {
      "type": "image",
      "url": "/uploads/assets/Explainx.ai_RAG_p6_img0.png",
      "filename": "Explainx.ai_RAG.pdf",
      "modality": "pdf_image",
      "page": 6,
      "caption": "Embedded image from Explainx.ai_RAG.pdf, page 6"
    }
  ],
  "tools_used": [],
  "sources": [
    {
      "filename": "Explainx.ai_RAG.pdf",
      "chunk_index": 8,
      "modality": "text",
      "rrf_score": 0.03279,
      "rerank_score": 8.2956
    }
  ]
}
```

### List & Test MCP Tools

```bash
# Discover tools from the standalone MCP server
curl -s "http://localhost:8000/api/mcp/tools" \
  -H "X-API-Key: dev-secret-api-key-123" | python3 -m json.tool

# Trigger automatic tool calling via /api/chat
curl -s -X POST "http://localhost:8000/api/chat" \
  -H "X-API-Key: dev-secret-api-key-123" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "mcp-test",
    "question": "How many documents and chunks are currently indexed?"
  }' | python3 -m json.tool
```

### Reset Conversation Memory

```bash
curl -s -X DELETE "http://localhost:8000/api/chat/demo-session" \
  -H "X-API-Key: dev-secret-api-key-123"
```

---

## Roadmap

- [ ] Add local Whisper transcription (`faster-whisper`) for video and audio speech indexing
- [x] Add an interactive chat test page inside the Admin Portal with inline image/video/audio rendering
- [ ] Add Docker Compose deployment profile and CORS configuration for external frontends

---

## License

MIT License

---
## Contributors
[Sophonie Ngakoutou](https://github.com/Sopho-Ngak)