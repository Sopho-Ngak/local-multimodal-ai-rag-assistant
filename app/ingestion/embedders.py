from functools import lru_cache
import httpx
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from app.config import settings


def embed_text_ollama(text: str) -> list[float]:
    """Generates a 768-dim vector using native Ollama (nomic-embed-text)."""
    url = f"{settings.ollama_base_url}/api/embeddings"
    response = httpx.post(
        url,
        json={"model": settings.ollama_embed_model, "prompt": text},
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()["embedding"]


@lru_cache(maxsize=1)
def _load_clip():
    """Loads CLIP ViT-B/32 once into memory on CPU (~600 MB RAM)."""
    model = CLIPModel.from_pretrained(settings.clip_model_name)
    processor = CLIPProcessor.from_pretrained(settings.clip_model_name)
    model.eval()
    return model, processor


def embed_image_clip(image_path: str) -> list[float]:
    """Generates a normalized 512-dim CLIP vector for an image or video frame."""
    model, processor = _load_clip()
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        features = model.get_image_features(**inputs)
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        features = features / features.norm(dim=-1, keepdim=True)
    return features[0].tolist()


def embed_text_clip(text: str) -> list[float]:
    """Encodes a text query into the SAME 512-dim CLIP space to search images."""
    model, processor = _load_clip()
    inputs = processor(text=[text], return_tensors="pt", truncation=True)
    with torch.no_grad():
        features = model.get_text_features(**inputs)
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        features = features / features.norm(dim=-1, keepdim=True)
    return features[0].tolist()