import logging
from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

_LOADER_MAP = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": UnstructuredMarkdownLoader,
}


class DocumentLoader:
    def load_file(self, file_path: str | Path) -> List[Document]:
        path = Path(file_path).resolve()

        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        extension = path.suffix.lower()
        loader_class = _LOADER_MAP.get(extension)

        if loader_class is None:
            supported = ", ".join(_LOADER_MAP.keys())
            raise ValueError(
                f"Unsupported file type '{extension}'. "
                f"Supported types: {supported}"
            )

        logger.info("Loading document: %s (type=%s)", path.name, extension)
        loader = loader_class(str(path))
        documents = loader.load()

        for doc in documents:
            doc.metadata.setdefault("source", str(path))
            doc.metadata["file_name"] = path.name

        logger.info("Loaded %d page(s)/section(s) from '%s'", len(documents), path.name)
        return documents

    def load_directory(
        self,
        directory: str | Path,
        glob_pattern: str = "**/*",
    ) -> List[Document]:
        base = Path(directory).resolve()

        if not base.is_dir():
            raise NotADirectoryError(f"Not a directory: {base}")

        all_documents: List[Document] = []

        for file_path in base.glob(glob_pattern):
            if file_path.suffix.lower() not in _LOADER_MAP:
                continue
            try:
                docs = self.load_file(file_path)
                all_documents.extend(docs)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping '%s': %s", file_path.name, exc)

        logger.info(
            "Loaded %d total document(s) from directory '%s'",
            len(all_documents),
            base.name,
        )
        return all_documents
