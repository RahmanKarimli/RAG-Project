import logging
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from config import get_settings
from retrieval.embeddings import EmbeddingFactory

logger = logging.getLogger(__name__)


class VectorStoreManager:
    def __init__(self) -> None:
        self._settings = get_settings()
        self._store: VectorStore | None = None

    def _build_chroma(self) -> VectorStore:
        from langchain_chroma import Chroma

        logger.info(
            "Initialising ChromaDB (dir=%s, collection=%s)",
            self._settings.chroma_persist_directory,
            self._settings.chroma_collection_name,
        )
        return Chroma(
            collection_name=self._settings.chroma_collection_name,
            embedding_function=EmbeddingFactory.create(),
            persist_directory=self._settings.chroma_persist_directory,
        )

    def _build_milvus(self) -> VectorStore:
        from langchain_milvus import Milvus  # optional dep

        connection_args = {
            "host": self._settings.milvus_host,
            "port": self._settings.milvus_port,
        }
        logger.info(
            "Connecting to Milvus (%s:%d, collection=%s)",
            self._settings.milvus_host,
            self._settings.milvus_port,
            self._settings.milvus_collection_name,
        )
        return Milvus(
            embedding_function=EmbeddingFactory.create(),
            collection_name=self._settings.milvus_collection_name,
            connection_args=connection_args,
            auto_id=True,
        )

    @property
    def store(self) -> VectorStore:
        if self._store is None:
            backend = self._settings.vector_store_backend
            if backend == "chroma":
                self._store = self._build_chroma()
            elif backend == "milvus":
                self._store = self._build_milvus()
            else:
                raise ValueError(f"Unknown vector store backend: '{backend}'")
        return self._store

    def add_documents(self, documents: List[Document]) -> List[str]:
        if not documents:
            logger.warning("add_documents() called with empty list – nothing stored.")
            return []

        logger.info("Indexing %d chunk(s) into vector store…", len(documents))
        ids = self.store.add_documents(documents)
        logger.info("Successfully indexed %d chunk(s).", len(ids))
        return ids

    def as_retriever(self, top_k: int | None = None):
        k = top_k or self._settings.retrieval_top_k
        return self.store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": k * 3},
        )

    def similarity_search_with_score(
        self,
        query: str,
        top_k: int | None = None,
    ) -> List[Tuple[Document, float]]:
        k = top_k or self._settings.retrieval_top_k
        results = self.store.similarity_search_with_relevance_scores(query, k=k)

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def delete_collection(self) -> None:
        backend = self._settings.vector_store_backend
        if backend == "chroma":
            self.store.delete_collection()
            self._store = None
            logger.info("ChromaDB collection deleted.")
        else:
            logger.warning(
                "delete_collection() is not implemented for backend '%s'.", backend
            )
