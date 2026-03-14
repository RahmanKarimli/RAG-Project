"""
config.py
---------
Centralised configuration loaded from environment variables via pydantic-settings.
All modules import from here so secrets never live in source code.
"""

from functools import lru_cache
from typing import Literal
from dotenv import load_dotenv
import os

from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()

class Settings(BaseSettings):
    """Application-wide settings resolved from .env or environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── LLM ──────────────────────────────────────────────────────────────────
    llm_provider: Literal["openai", "gemini"] = "openai"
    openai_api_key: str = os.getenv("OPENAI_API_KEY")
    google_api_key: str = os.getenv("GOOGLE_API_KEY")

    # Model names
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    gemini_chat_model: str = "gemini-1.5-flash"
    gemini_embedding_model: str = "models/embedding-001"

    # ── Vector Store ──────────────────────────────────────────────────────────
    vector_store_backend: Literal["chroma", "milvus"] = "chroma"

    # ChromaDB
    chroma_persist_directory: str = "./chroma_db"
    chroma_collection_name: str = "rag_documents"

    # Milvus
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_collection_name: str = "rag_documents"

    # ── Text Splitting ────────────────────────────────────────────────────────
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # ── Retrieval ─────────────────────────────────────────────────────────────
    retrieval_top_k: int = 5
    similarity_score_threshold: float = 0.30  # below this → out-of-scope

    # ── LiveKit ───────────────────────────────────────────────────────────────
    livekit_url: str = os.getenv("LIVEKIT_URL")
    livekit_api_key: str = os.getenv("LIVEKIT_API_KEY")
    livekit_api_secret: str = os.getenv("LIVEKIT_API_SECRET")

    # STT / TTS provider selection
    stt_provider: Literal["deepgram", "openai_whisper"] = "deepgram"
    tts_provider: Literal["elevenlabs", "openai_tts"] = "openai_tts"
    deepgram_api_key: str = ""
    elevenlabs_api_key: str = ""

    # ── FastAPI ───────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_debug: bool = False
    allowed_origins: list[str] = ["*"]

    # ── Memory ────────────────────────────────────────────────────────────────
    memory_max_tokens: int = 4000  # token budget for conversation buffer


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()
