import logging
from functools import lru_cache

from langchain_core.embeddings import Embeddings

from config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingFactory:
    @staticmethod
    @lru_cache(maxsize=1)
    def create() -> Embeddings:
        settings = get_settings()
        provider = settings.llm_provider

        if provider == "openai":
            from langchain_openai import OpenAIEmbeddings

            logger.info(
                "Using OpenAI embeddings: %s", settings.openai_embedding_model
            )
            return OpenAIEmbeddings(
                model=settings.openai_embedding_model,
                openai_api_key=settings.openai_api_key,
            )

        if provider == "gemini":
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            logger.info(
                "Using Google Gemini embeddings: %s",
                settings.gemini_embedding_model,
            )
            return GoogleGenerativeAIEmbeddings(
                model=settings.gemini_embedding_model,
                google_api_key=settings.google_api_key,
            )

        raise ValueError(
            f"Unknown LLM provider '{provider}'. "
            "Set LLM_PROVIDER to 'openai' or 'gemini' in your .env file."
        )
