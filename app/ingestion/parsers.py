from dataclasses import dataclass, field
from pathlib import Path
import pymupdf    # PyMuPDF
import cv2
from app.config import settings


@dataclass
class ExtractedItem:
    modality: str               # 'text', 'pdf_image', 'image', 'video_frame'
    content: str | None = None  # Text body (if applicable)
    asset_path: str | None = None  # Saved PNG/JPG path (for CLIP & UI preview)
    metadata: dict = field(default_factory=dict)


ASSETS_DIR = Path(settings.upload_dir) / "assets"


def parse_txt(file_path: Path) -> list[ExtractedItem]:
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    return [
        ExtractedItem(
            modality="text",
            content=text,
            metadata={"source": file_path.name},
        )
    ]
    

def parse_audio(file_path: Path) -> list[ExtractedItem]:
    """Stores an audio record (add Whisper transcription here if needed)."""
    return [
        ExtractedItem(
            modality="audio",
            content=f"Audio file: {file_path.name}",
            asset_path=str(file_path),
            metadata={"source": file_path.name},
        )
    ]


def parse_pdf(file_path: Path) -> list[ExtractedItem]:
    items: list[ExtractedItem] = []
    # doc = pymupdf.open(file_path)
    doc = pymupdf.open(file_path)

    for page_idx, page in enumerate(doc):
        page_num = page_idx + 1

        # 1. Extract text on this page
        text = page.get_text("text").strip()
        if text:
            items.append(
                ExtractedItem(
                    modality="text",
                    content=text,
                    metadata={"source": file_path.name, "page": page_num},
                )
            )

        # 2. Extract embedded images on this page
        for img_idx, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            base_image = doc.extract_image(xref)
            ext = base_image["ext"]
            img_bytes = base_image["image"]

            asset_name = f"{file_path.stem}_p{page_num}_img{img_idx}.{ext}"
            asset_path = ASSETS_DIR / asset_name
            asset_path.write_bytes(img_bytes)

            items.append(
                ExtractedItem(
                    modality="pdf_image",
                    content=f"Embedded image from {file_path.name}, page {page_num}",
                    asset_path=str(asset_path),
                    metadata={
                        "source": file_path.name,
                        "page": page_num,
                        "image_index": img_idx,
                    },
                )
            )

    doc.close()
    return items

import pdfplumber

def parse_pdf_plumber(file_path: Path) -> list[ExtractedItem]:
    items: list[ExtractedItem] = []

    with pdfplumber.open(file_path) as pdf:
        for page_idx, page in enumerate(pdf.pages):
            page_num = page_idx + 1

            # 1. Extract text on this page
            text = (page.extract_text() or "").strip()
            if text:
                items.append(
                    ExtractedItem(
                        modality="text",
                        content=text,
                        metadata={"source": file_path.name, "page": page_num},
                    )
                )

            # 2. Extract embedded images on this page
            for img_idx, img in enumerate(page.images):
                # Crop the page to the image's bounding box and render as PNG
                bbox = (img["x0"], img["top"], img["x1"], img["bottom"])
                
                # Guard against malformed/zero-dimension image boxes
                if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                    continue

                cropped = page.crop(bbox)
                page_image = cropped.to_image(resolution=150)

                asset_name = f"{file_path.stem}_p{page_num}_img{img_idx}.png"
                asset_path = ASSETS_DIR / asset_name
                page_image.save(asset_path, format="PNG")

                items.append(
                    ExtractedItem(
                        modality="pdf_image",
                        content=f"Embedded image from {file_path.name}, page {page_num}",
                        asset_path=str(asset_path),
                        metadata={
                            "source": file_path.name,
                            "page": page_num,
                            "image_index": img_idx,
                        },
                    )
                )

    return items


def parse_image(file_path: Path) -> list[ExtractedItem]:
    return [
        ExtractedItem(
            modality="image",
            content=f"Image file: {file_path.name}",
            asset_path=str(file_path),
            metadata={"source": file_path.name},
        )
    ]


def parse_video(file_path: Path, interval_sec: int = 5) -> list[ExtractedItem]:
    """Extracts 1 keyframe every `interval_sec` seconds for CLIP embedding."""
    items: list[ExtractedItem] = []
    cap = cv2.VideoCapture(str(file_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    frame_interval = max(1, int(fps * interval_sec))

    frame_idx = 0
    saved = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            timestamp_sec = round(frame_idx / fps, 1)
            asset_name = f"{file_path.stem}_t{int(timestamp_sec)}s.jpg"
            asset_path = ASSETS_DIR / asset_name
            cv2.imwrite(str(asset_path), frame)

            items.append(
                ExtractedItem(
                    modality="video_frame",
                    content=f"Video frame from {file_path.name} at {timestamp_sec}s",
                    asset_path=str(asset_path),
                    metadata={"source": file_path.name, "timestamp_sec": timestamp_sec},
                )
            )
            saved += 1

        frame_idx += 1

    cap.release()
    return items


def route_and_parse(file_path: Path) -> tuple[str, list[ExtractedItem]]:
    ext = file_path.suffix.lower()
    if ext in {".txt", ".md"}:
        return "txt", parse_txt(file_path)
    if ext == ".pdf":
        return "pdf", parse_pdf(file_path)
    if ext in {".png", ".jpg", ".jpeg", ".webp"}:
        return "image", parse_image(file_path)
    if ext in {".mp4", ".mov", ".avi", ".mkv"}:
        return "video", parse_video(file_path)
    if ext in {".mp3", ".wav", ".m4a", ".ogg", ".flac"}:
        return "audio", parse_audio(file_path)
    raise ValueError(f"Unsupported file type: {ext}")