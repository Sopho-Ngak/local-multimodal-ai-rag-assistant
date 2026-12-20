from pathlib import Path
import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    database_url: str
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_llm_model: str = os.getenv("OLLAMA_LLM_MODEL", "gemma4:e2b")
    ollama_embed_model: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text:latest")
    clip_model_name: str = os.getenv("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
    upload_dir: str = "uploads"
    chunk_size: int = 800
    chunk_overlap: int = 150

    # Auth
    admin_username: str = os.getenv("ADMIN_USERNAME")
    admin_password: str = os.environ["ADMIN_PASSWORD"]
    api_key: str = os.environ["API_KEY"]
    session_secret: str = ""
    session_https_only: bool = False

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
(Path(settings.upload_dir) / "assets").mkdir(parents=True, exist_ok=True)