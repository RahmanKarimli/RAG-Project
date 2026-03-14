import logging
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import get_settings

logger = logging.getLogger(__name__)


class DocumentSplitter:
    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
            is_separator_regex=False,
        )

        logger.debug(
            "DocumentSplitter ready (chunk_size=%d, overlap=%d)",
            self.chunk_size,
            self.chunk_overlap,
        )

    def split(self, documents: List[Document]) -> List[Document]:
        if not documents:
            logger.warning("split() called with an empty document list.")
            return []

        chunks: List[Document] = []

        for doc in documents:
            raw_chunks = self._splitter.split_documents([doc])

            for idx, chunk in enumerate(raw_chunks):
                chunk.metadata = {
                    **doc.metadata,
                    **chunk.metadata,
                    "chunk_index": idx,
                    "total_chunks": len(raw_chunks),
                }
                chunks.append(chunk)

        logger.info(
            "Split %d document(s) into %d chunk(s) "
            "(chunk_size=%d, overlap=%d)",
            len(documents),
            len(chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunks

    def split_text(self, text: str, source: str = "inline") -> List[Document]:
        doc = Document(page_content=text, metadata={"source": source})
        return self.split([doc])
