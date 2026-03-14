import os
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

os.environ.update({
    "LLM_PROVIDER": "openai",
    "OPENAI_API_KEY": "test-key",
    "VECTOR_STORE_BACKEND": "chroma",
    "CHROMA_PERSIST_DIRECTORY": "/tmp/test_chroma",
    "SIMILARITY_SCORE_THRESHOLD": "0.30",
    "LIVEKIT_API_KEY": "test-livekit-key",
    "LIVEKIT_API_SECRET": "test-livekit-secret",
})


@pytest.fixture
def sample_docs() -> list[Document]:
    return [
        Document(
            page_content="LangChain is a framework for building LLM applications.",
            metadata={"source": "/docs/lc.txt", "file_name": "lc.txt"},
        ),
        Document(
            page_content="ChromaDB is an open-source vector database used for RAG.",
            metadata={"source": "/docs/chroma.txt", "file_name": "chroma.txt"},
        ),
    ]


@pytest.fixture
def mock_vector_store(sample_docs):
    vs = MagicMock()
    vs.similarity_search_with_score.return_value = [(sample_docs[0], 0.85)]
    vs.add_documents.return_value = ["id-1", "id-2"]
    retriever = MagicMock()
    retriever.invoke.return_value = sample_docs
    vs.as_retriever.return_value = retriever
    return vs


@pytest.fixture
def mock_rag_chain():
    from agent.rag_chain import RAGResponse
    chain = MagicMock()
    chain.query.return_value = RAGResponse(
        answer="LangChain is a framework for LLM apps.",
        sources=[{"file_name": "lc.txt", "source": "/docs/lc.txt",
                  "chunk_index": 0, "page": None, "snippet": "LangChain..."}],
        is_in_scope=True,
        best_score=0.85,
    )
    return chain


@pytest.fixture
def test_client(mock_rag_chain, mock_vector_store):
    from api.routes import _get_rag_chain, _get_vector_store
    from main import create_app

    app = create_app()
    app.dependency_overrides[_get_vector_store] = lambda: mock_vector_store
    app.dependency_overrides[_get_rag_chain] = lambda: mock_rag_chain

    from fastapi.testclient import TestClient
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()
