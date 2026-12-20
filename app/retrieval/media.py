from app.db import pool


def _to_url(path: str | None) -> str | None:
    if not path:
        return None
    normalized = path.replace("\\", "/")
    return normalized if normalized.startswith("/") else "/" + normalized


def fetch_attached_media(top_chunks: list[dict], max_items: int = 6) -> list[dict]:
    """
    Collects visual and video/audio assets attached to `top_chunks`:
      - For images/pdf_images: returns `type: "image"`, `url: <image.png>`
      - For video frames: returns `type: "video"`, `url: <video.mp4>`, `thumbnail_url: <frame.jpg>`, `timestamp_sec`
    """
    seen_urls: set[str] = set()
    media: list[dict] = []

    def _add(item: dict):
        url = item.get("url")
        if url and url not in seen_urls and len(media) < max_items:
            seen_urls.add(url)
            media.append(item)

    # Gather document IDs/filenames from top_chunks to look up original file_path & file_type
    filenames = list({c["filename"] for c in top_chunks})
    doc_info: dict[str, dict] = {}
    if filenames:
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT filename, file_type, file_path FROM documents WHERE filename = ANY(%s);",
                    (filenames,),
                )
                for fn, ftype, fpath in cur.fetchall():
                    doc_info[fn] = {"file_type": ftype, "file_url": _to_url(fpath)}

    # 1. Direct hits in top_chunks (now properly handles video & audio!)
    for c in top_chunks:
        info = doc_info.get(c["filename"], {})
        ftype = info.get("file_type")
        source_url = info.get("file_url")
        asset_url = c.get("asset_url")

        if ftype == "video" and source_url:
            ts = c["metadata"].get("timestamp_sec", 0)
            _add({
                "type": "video",
                "url": f"{source_url}#t={ts}",
                "source_video_url": source_url,
                "thumbnail_url": asset_url,
                "filename": c["filename"],
                "modality": c["modality"],
                "timestamp_sec": ts,
                "caption": (c.get("content") or c["filename"])[:140],
            })
        elif ftype == "audio" and source_url:
            _add({
                "type": "audio",
                "url": source_url,
                "filename": c["filename"],
                "modality": c["modality"],
                "caption": (c.get("content") or c["filename"])[:140],
            })
        elif asset_url:
            _add({
                "type": "image",
                "url": asset_url,
                "filename": c["filename"],
                "modality": c["modality"],
                "page": c["metadata"].get("page"),
                "caption": (c.get("content") or c["filename"])[:140],
            })

    # 2. Sibling PDF images on the same (filename, page) as matched text chunks
    doc_pages = {
        (c["filename"], int(c["metadata"]["page"]))
        for c in top_chunks
        if c["metadata"].get("page") is not None
    }

    if doc_pages and len(media) < max_items:
        with pool.connection() as conn:
            with conn.cursor() as cur:
                for filename, page in doc_pages:
                    cur.execute(
                        """
                        SELECT d.filename, d.file_type, d.file_path,
                               c.modality, c.asset_path, c.content, c.metadata
                        FROM knowledge_chunks c
                        JOIN documents d ON d.id = c.document_id
                        WHERE d.filename = %s
                          AND c.asset_path IS NOT NULL
                          AND (c.metadata->>'page')::int = %s
                        ORDER BY c.chunk_index
                        LIMIT 4;
                        """,
                        (filename, page),
                    )
                    for r in cur.fetchall():
                        _add({
                            "type": "image",
                            "url": _to_url(r[4]),
                            "filename": r[0],
                            "modality": r[3],
                            "page": r[6].get("page"),
                            "caption": (r[5] or r[0])[:140],
                        })

    return media