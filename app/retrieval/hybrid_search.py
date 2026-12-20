from app.db import pool
from app.ingestion.embedders import embed_text_clip, embed_text_ollama


def hybrid_search(
    query: str,
    candidate_limit: int = 15,
    rrf_k: int = 60,
    include_images: bool = True,
) -> list[dict]:
    """
    Combines 3 PostgreSQL retrieval signals using Reciprocal Rank Fusion (RRF):
      1. Semantic text search (pgvector HNSW on text_embedding)
      2. Keyword full-text search (GIN on search_vector)
      3. Multimodal visual search (pgvector HNSW on clip_embedding)
    """
    text_vec = embed_text_ollama(query)
    clip_vec = embed_text_clip(query) if include_images else None

    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH semantic_text AS (
                    SELECT id,
                           ROW_NUMBER() OVER (ORDER BY text_embedding <=> %s::vector) AS rank
                    FROM knowledge_chunks
                    WHERE text_embedding IS NOT NULL
                    ORDER BY text_embedding <=> %s::vector
                    LIMIT %s
                ),
                keyword_fts AS (
                    SELECT id,
                           ROW_NUMBER() OVER (
                               ORDER BY ts_rank_cd(search_vector, websearch_to_tsquery('english', %s)) DESC
                           ) AS rank
                    FROM knowledge_chunks
                    WHERE search_vector @@ websearch_to_tsquery('english', %s)
                    LIMIT %s
                ),
                semantic_clip AS (
                    SELECT id,
                           ROW_NUMBER() OVER (ORDER BY clip_embedding <=> %s::vector) AS rank
                    FROM knowledge_chunks
                    WHERE %s::vector IS NOT NULL AND clip_embedding IS NOT NULL
                    ORDER BY clip_embedding <=> %s::vector
                    LIMIT %s
                ),
                rrf AS (
                    SELECT id, SUM(score) AS rrf_score
                    FROM (
                        SELECT id, 1.0 / (%s + rank) AS score FROM semantic_text
                        UNION ALL
                        SELECT id, 1.0 / (%s + rank) AS score FROM keyword_fts
                        UNION ALL
                        SELECT id, 1.0 / (%s + rank) AS score FROM semantic_clip
                    ) combined
                    GROUP BY id
                )
                SELECT c.id, d.filename, c.chunk_index, c.modality,
                       c.content, c.asset_path, c.metadata, r.rrf_score
                FROM rrf r
                JOIN knowledge_chunks c ON c.id = r.id
                JOIN documents d ON d.id = c.document_id
                ORDER BY r.rrf_score DESC
                LIMIT %s;
                """,
                (
                    text_vec, text_vec, candidate_limit,
                    query, query, candidate_limit,
                    clip_vec, clip_vec, clip_vec, candidate_limit,
                    rrf_k, rrf_k, rrf_k,
                    candidate_limit,
                ),
            )
            rows = cur.fetchall()

    return [
        {
            "id": str(r[0]),
            "filename": r[1],
            "chunk_index": r[2],
            "modality": r[3],
            "content": r[4] or "",
            "asset_url": "/" + r[5].replace("\\", "/") if r[5] else None,
            "metadata": r[6],
            "rrf_score": round(float(r[7]), 5),
        }
        for r in rows
    ]