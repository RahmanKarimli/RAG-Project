import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes import router
from config import get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    settings = get_settings()

    logger.info("─── Voice RAG System starting up ───────────────────────────")
    logger.info("  LLM provider    : %s", settings.llm_provider)
    logger.info("  Vector store    : %s", settings.vector_store_backend)
    logger.info("  STT provider    : %s", settings.stt_provider)
    logger.info("  TTS provider    : %s", settings.tts_provider)
    logger.info("  LiveKit URL     : %s", settings.livekit_url)
    logger.info("────────────────────────────────────────────────────────────")

    try:
        from retrieval.vector_store import VectorStoreManager
        _vs = VectorStoreManager()
        _ = _vs.store
        logger.info("Vector store ready.")
    except Exception as exc:
        logger.warning("Vector store pre-warm failed (will retry on first request): %s", exc)

    yield

    logger.info("Voice RAG System shutting down.")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Voice-Enabled RAG System",
        description=(
            "A production-ready Retrieval-Augmented Generation API with "
            "real-time voice support via LiveKit."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc):
        logger.exception("Unhandled exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "An unexpected error occurred. Please try again."},
        )

    app.include_router(router, prefix="/api/v1")

    return app


app = create_app()



if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_debug,
        log_level="info",
    )
