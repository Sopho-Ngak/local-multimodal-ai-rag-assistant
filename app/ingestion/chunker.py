from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.config import settings
from app.ingestion.parsers import ExtractedItem

splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.chunk_size,
    chunk_overlap=settings.chunk_overlap,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def chunk_items(items: list[ExtractedItem]) -> list[ExtractedItem]:
    """Splits text items into overlapping chunks; leaves image/frame items intact."""
    chunks: list[ExtractedItem] = []

    for item in items:
        if item.modality == "text" and item.content:
            split_texts = splitter.split_text(item.content)
            for idx, txt in enumerate(split_texts):
                meta = {**item.metadata, "sub_chunk": idx}
                chunks.append(
                    ExtractedItem(
                        modality="text",
                        content=txt,
                        asset_path=None,
                        metadata=meta,
                    )
                )
        else:
            # Visual assets (pdf_image, image, video_frame) stay 1:1
            chunks.append(item)

    return chunks