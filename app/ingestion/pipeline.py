import json
from pathlib import Path
from app.db import pool
from app.ingestion.parsers import route_and_parse
from app.ingestion.chunker import chunk_items
from app.ingestion.embedders import embed_text_ollama, embed_image_clip


def ingest_file(file_path: Path) -> str:
    """
    Full ingestion workflow:
      1. Register file in `documents` (status = 'processing')
      2. Parse raw file -> ExtractedItems
      3. Chunk text items (keep visual assets 1:1)
      4. Generate text_embedding (768d) and/or clip_embedding (512d)
      5. Insert into `knowledge_chunks` & update document status = 'indexed'
    """
    file_type, raw_items = route_and_parse(file_path)
    file_size = file_path.stat().st_size

    with pool.connection() as conn:
        with conn.cursor() as cur:
            # 1. Create parent document record
            cur.execute(
                """
                INSERT INTO documents (filename, file_type, file_path, file_size_bytes, status)
                VALUES (%s, %s, %s, %s, 'processing')
                RETURNING id;
                """,
                (file_path.name, file_type, str(file_path), file_size),
            )
            doc_id = str(cur.fetchone()[0])
            conn.commit()

            try:
                # 2. Chunk items
                chunks = chunk_items(raw_items)

                # 3. Embed & insert each chunk
                for idx, chunk in enumerate(chunks):
                    text_vec = (
                        embed_text_ollama(chunk.content)
                        if chunk.content
                        else None
                    )
                    clip_vec = (
                        embed_image_clip(chunk.asset_path)
                        if chunk.asset_path
                        else None
                    )

                    cur.execute(
                        """
                        INSERT INTO knowledge_chunks
                            (document_id, chunk_index, modality, content, asset_path,
                             metadata, text_embedding, clip_embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
                        """,
                        (
                            doc_id,
                            idx,
                            chunk.modality,
                            chunk.content,
                            chunk.asset_path,
                            json.dumps(chunk.metadata),
                            text_vec,
                            clip_vec,
                        ),
                    )

                # 4. Mark document as indexed
                cur.execute(
                    """
                    UPDATE documents
                    SET status = 'indexed', chunk_count = %s
                    WHERE id = %s;
                    """,
                    (len(chunks), doc_id),
                )
                conn.commit()
                print(f"[OK] Indexed '{file_path.name}' -> {len(chunks)} chunks (doc_id={doc_id})")
                return doc_id

            except Exception as e:
                conn.rollback()
                cur.execute(
                    "UPDATE documents SET status = 'failed', error_message = %s WHERE id = %s;",
                    (str(e), doc_id),
                )
                conn.commit()
                raise