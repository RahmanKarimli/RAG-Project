"""
api/routes.py
-------------
All FastAPI route handlers, grouped by feature area:

  /health         - Liveness probe.
  /ingest         - Ingest documents into the vector store.
  /query          - Text-based RAG query.
  /voice/token    - Issue a LiveKit JWT for a browser/mobile client.
  /session/clear  - Reset conversation memory for a session.

Dependencies are injected via FastAPI's Depends() mechanism, making
every handler trivially testable by overriding the dependency in tests.
"""

import logging
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from agent.rag_chain import RAGChain
from api.models import (
    ClearSessionRequest,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceDocument,
    VoiceRoomRequest,
    VoiceRoomResponse,
)
from config import get_settings
from ingestion.document_loader import DocumentLoader
from ingestion.text_splitter import DocumentSplitter
from retrieval.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_vector_store() -> VectorStoreManager:
    return VectorStoreManager()


def _get_rag_chain(
    vs: VectorStoreManager = Depends(_get_vector_store),
) -> RAGChain:
    return RAGChain(vector_store=vs)


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Returns 200 OK when the service is running."""
    return HealthResponse()


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Ingestion"],
    summary="Ingest documents into the vector store",
)
async def ingest_documents(
    body: IngestRequest,
    vs: VectorStoreManager = Depends(_get_vector_store),
) -> IngestResponse:
    """
    Load, split, embed, and store documents.

    Provide either a ``directory`` path (server-side) or raw ``text``.
    """
    loader = DocumentLoader()
    splitter = DocumentSplitter()

    try:
        if body.directory:
            documents = loader.load_directory(body.directory)
        else:
            documents = splitter.split_text(
                body.text,
                source=body.source_label,
            )
            vs.add_documents(documents)
            return IngestResponse(
                chunks_indexed=len(documents),
                message=f"Indexed {len(documents)} inline text chunk(s).",
            )

        chunks = splitter.split(documents)
        ids = vs.add_documents(chunks)

        return IngestResponse(
            chunks_indexed=len(ids),
            message=f"Successfully indexed {len(ids)} chunk(s) from '{body.directory}'.",
        )

    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Ingestion error: {exc}") from exc


@router.post(
    "/ingest/upload",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Ingestion"],
    summary="Upload and ingest a file",
)
async def ingest_upload(
    file: UploadFile = File(...),
    vs: VectorStoreManager = Depends(_get_vector_store),
) -> IngestResponse:
    """
    Accept a file upload (PDF, TXT, MD) and ingest it into the vector store.
    The file is saved to a temporary location on disk for processing.
    """
    import tempfile

    allowed_extensions = {".pdf", ".txt", ".md"}
    suffix = Path(file.filename or "upload.txt").suffix.lower()
    if suffix not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {allowed_extensions}",
        )

    try:
        content = await file.read()

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        loader = DocumentLoader()
        splitter = DocumentSplitter()
        documents = loader.load_file(tmp_path)
        chunks = splitter.split(documents)
        ids = vs.add_documents(chunks)

        return IngestResponse(
            chunks_indexed=len(ids),
            message=f"Indexed {len(ids)} chunk(s) from uploaded file '{file.filename}'.",
        )

    except Exception as exc:
        logger.exception("Upload ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post(
    "/query",
    response_model=QueryResponse,
    tags=["RAG"],
    summary="Ask a question about the ingested documents",
)
async def query(
    body: QueryRequest,
    chain: RAGChain = Depends(_get_rag_chain),
) -> QueryResponse:
    """
    Run a conversational RAG query.

    Supply the same ``session_id`` across multiple turns to enable memory.
    """
    try:
        result = chain.query(body.question, session_id=body.session_id)
    except Exception as exc:
        logger.exception("Query failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return QueryResponse(
        answer=result.answer,
        sources=[SourceDocument(**s) for s in result.sources],
        is_in_scope=result.is_in_scope,
        session_id=body.session_id,
    )


@router.post(
    "/voice/token",
    response_model=VoiceRoomResponse,
    tags=["Voice"],
    summary="Issue a LiveKit access token for the voice interface",
)
async def get_voice_token(body: VoiceRoomRequest) -> VoiceRoomResponse:
    """
    Generate a short-lived LiveKit JWT so a browser client can join the
    voice room and talk to the RAG agent.
    """
    settings = get_settings()

    try:
        from livekit.api import AccessToken, VideoGrants

        token = (
            AccessToken(settings.livekit_api_key, settings.livekit_api_secret)
            .with_identity(body.participant_name)
            .with_name(body.participant_name)
            .with_grants(
                VideoGrants(
                    room_join=True,
                    room=body.room_name,
                    can_publish=True,
                    can_subscribe=True,
                )
            )
        )
        return VoiceRoomResponse(
            token=token.to_jwt(),
            room_name=body.room_name,
            livekit_url=settings.livekit_url,
        )
    except ImportError:
        raise HTTPException(
            status_code=501,
            detail="LiveKit SDK not installed. Run: pip install livekit",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post(
    "/session/clear",
    tags=["Session"],
    summary="Clear conversation memory for a session",
)
async def clear_session(
    body: ClearSessionRequest,
    chain: RAGChain = Depends(_get_rag_chain),
) -> dict:
    """Wipe the conversation buffer for the given session_id."""
    chain.clear_session(body.session_id)
    return {"message": f"Session '{body.session_id}' cleared."}
