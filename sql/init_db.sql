-- 1. Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Master table tracking every uploaded file (Admin Portal view)
CREATE TABLE documents (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    filename        TEXT NOT NULL,
    file_type       TEXT NOT NULL,          -- 'txt', 'pdf', 'image', 'video'
    file_path       TEXT NOT NULL,          -- Local path in /uploads
    file_size_bytes BIGINT,
    status          TEXT DEFAULT 'pending', -- 'pending', 'processing', 'indexed', 'failed'
    chunk_count     INT DEFAULT 0,
    error_message   TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- 3. Text & Image Chunks with Dual Vector Columns + Full-Text Search
CREATE TABLE knowledge_chunks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id     UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index     INT NOT NULL,
    modality        TEXT NOT NULL,          -- 'text', 'pdf_image', 'image', 'video_frame', 'video_transcript'
    content         TEXT,                   -- Text chunk or transcript (NULL for pure image if no OCR)
    asset_path      TEXT,                   -- Path to extracted image/keyframe for UI preview
    metadata        JSONB DEFAULT '{}',     -- {"page": 3, "timestamp_sec": 45, "source": "manual.pdf"}

    -- DUAL EMBEDDINGS (Option B)
    text_embedding  vector(768),            -- From Ollama nomic-embed-text
    clip_embedding  vector(512),            -- From local CLIP ViT-B/32 (images & text-to-image)

    -- KEYWORD SEARCH (Hybrid Search)
    -- Auto-computed weighted TSVECTOR kept always in sync by PostgreSQL
    search_vector   tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(content, ''))
    ) STORED,

    created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- 4. Short-Term Conversation Memory (per session_id)
CREATE TABLE chat_messages (
    id              BIGSERIAL PRIMARY KEY,
    session_id      TEXT NOT NULL,
    role            TEXT NOT NULL,          -- 'user', 'assistant', 'tool'
    content         TEXT NOT NULL,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- Admin sessions are checked and revoked server-side on sign-out.
CREATE TABLE IF NOT EXISTS admin_sessions (
    session_id      TEXT PRIMARY KEY,
    expires_at      TIMESTAMPTZ NOT NULL
);

-- ============================================================
-- INDEXING STRATEGIES (Crucial for large document collections)
-- ============================================================

-- HNSW Index for fast approximate nearest neighbor search on TEXT vectors
-- (Better recall & no training step required compared to IVFFlat)
CREATE INDEX idx_chunks_text_hnsw
    ON knowledge_chunks USING hnsw (text_embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- HNSW Index for CLIP multimodal vectors
CREATE INDEX idx_chunks_clip_hnsw
    ON knowledge_chunks USING hnsw (clip_embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- GIN Index for fast Keyword / Full-Text Search
CREATE INDEX idx_chunks_fts
    ON knowledge_chunks USING gin (search_vector);

-- Standard B-Tree indexes for filtering & memory lookup
CREATE INDEX idx_chunks_doc_id ON knowledge_chunks (document_id);
CREATE INDEX idx_chunks_modality ON knowledge_chunks (modality);
CREATE INDEX idx_chat_session ON chat_messages (session_id, created_at);