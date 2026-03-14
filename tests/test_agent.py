"""tests/test_agent.py – essential RAGChain and memory tests."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from agent.guardrails import Guardrails, GuardrailResult
from agent.memory import MemoryManager, get_session_history
from agent.rag_chain import RAGChain, RAGResponse


def _make_chain(mock_vector_store, in_scope=True, score=0.85):
    mock_guardrails = MagicMock(spec=Guardrails)
    mock_guardrails.check.return_value = GuardrailResult(
        is_in_scope=in_scope,
        best_score=score,
        refusal_message=None if in_scope else "Out of scope.",
    )
    mock_llm = MagicMock()
    return RAGChain(vector_store=mock_vector_store, guardrails=mock_guardrails, llm=mock_llm)


class TestRAGChain:

    def test_in_scope_query_returns_rag_response(self, mock_vector_store, sample_docs):
        chain = _make_chain(mock_vector_store)
        with patch.object(chain, "_chain_with_history") as mock_chain:
            mock_chain.invoke.return_value = {
                "answer": "LangChain is a framework.",
                "context": sample_docs[:1],
            }
            result = chain.query("What is LangChain?", session_id="s1")
        assert isinstance(result, RAGResponse)
        assert result.is_in_scope is True
        assert len(result.answer) > 0

    def test_out_of_scope_returns_refusal(self, mock_vector_store):
        chain = _make_chain(mock_vector_store, in_scope=False, score=0.02)
        result = chain.query("Random question", session_id="s2")
        assert result.is_in_scope is False
        assert "scope" in result.answer.lower()

    def test_sources_deduplicated(self, mock_vector_store, sample_docs):
        chain = _make_chain(mock_vector_store)
        dup = sample_docs[0]  # same doc twice in context
        with patch.object(chain, "_chain_with_history") as mock_chain:
            mock_chain.invoke.return_value = {"answer": "ok", "context": [dup, dup]}
            result = chain.query("test", session_id="s3")
        assert len(result.sources) == 1


class TestMemoryManager:

    def setup_method(self):
        for sid in MemoryManager.list_sessions():
            MemoryManager.clear(sid)

    def test_same_session_same_object(self):
        h1 = get_session_history("abc")
        h2 = get_session_history("abc")
        assert h1 is h2

    def test_different_sessions_isolated(self):
        assert get_session_history("x") is not get_session_history("y")

    def test_clear_creates_fresh_object(self):
        h1 = get_session_history("clr")
        MemoryManager.clear("clr")
        h2 = get_session_history("clr")
        assert h1 is not h2
