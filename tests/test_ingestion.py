"""tests/test_ingestion.py – essential document splitting tests."""

import tempfile
from pathlib import Path

import pytest
from langchain_core.documents import Document

from ingestion.document_loader import DocumentLoader
from ingestion.text_splitter import DocumentSplitter


class TestDocumentSplitter:

    def test_splits_into_multiple_chunks(self, sample_docs):
        splitter = DocumentSplitter(chunk_size=50, chunk_overlap=5)
        chunks = splitter.split(sample_docs)
        assert len(chunks) >= len(sample_docs)

    def test_chunk_carries_source_metadata(self, sample_docs):
        chunks = DocumentSplitter(chunk_size=50, chunk_overlap=5).split(sample_docs)
        for chunk in chunks:
            assert "source" in chunk.metadata
            assert "chunk_index" in chunk.metadata

    def test_empty_input_returns_empty(self):
        assert DocumentSplitter().split([]) == []

    def test_split_text_convenience(self):
        chunks = DocumentSplitter(chunk_size=50, chunk_overlap=5).split_text(
            "word " * 100, source="inline"
        )
        assert len(chunks) > 1
        assert all(c.metadata["source"] == "inline" for c in chunks)


class TestDocumentLoader:

    def test_loads_txt_file(self):
        with tempfile.NamedTemporaryFile(suffix=".txt", mode="w", delete=False) as f:
            f.write("Hello from a test file.")
            path = f.name
        docs = DocumentLoader().load_file(path)
        assert len(docs) >= 1
        assert "source" in docs[0].metadata

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            DocumentLoader().load_file("/no/such/file.txt")

    def test_unsupported_extension_raises(self):
        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            path = f.name
        with pytest.raises(ValueError, match="Unsupported"):
            DocumentLoader().load_file(path)
