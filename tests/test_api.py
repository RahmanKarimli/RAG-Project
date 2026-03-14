"""tests/test_api.py – essential FastAPI endpoint tests."""

import io
import pytest
from agent.rag_chain import RAGResponse


class TestHealth:
    def test_returns_ok(self, test_client):
        r = test_client.get("/api/v1/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


class TestIngest:
    def test_inline_text_returns_201(self, test_client):
        r = test_client.post("/api/v1/ingest", json={"text": "Some content."})
        assert r.status_code == 201
        assert "chunks_indexed" in r.json()

    def test_missing_fields_returns_422(self, test_client):
        assert test_client.post("/api/v1/ingest", json={}).status_code == 422

    def test_upload_txt_returns_201(self, test_client):
        r = test_client.post(
            "/api/v1/ingest/upload",
            files={"file": ("doc.txt", io.BytesIO(b"test content"), "text/plain")},
        )
        assert r.status_code == 201

    def test_upload_unsupported_returns_400(self, test_client):
        r = test_client.post(
            "/api/v1/ingest/upload",
            files={"file": ("data.csv", io.BytesIO(b"a,b"), "text/csv")},
        )
        assert r.status_code == 400


class TestQuery:
    def test_valid_query_returns_200(self, test_client):
        r = test_client.post("/api/v1/query", json={"question": "What is LangChain?"})
        assert r.status_code == 200

    def test_response_has_required_fields(self, test_client):
        data = test_client.post("/api/v1/query", json={"question": "test?"}).json()
        assert all(k in data for k in ("answer", "sources", "is_in_scope", "session_id"))

    def test_empty_question_returns_422(self, test_client):
        assert test_client.post("/api/v1/query", json={"question": ""}).status_code == 422

    def test_out_of_scope_flagged(self, test_client, mock_rag_chain):
        mock_rag_chain.query.return_value = RAGResponse(
            answer="Out of scope.", sources=[], is_in_scope=False, best_score=0.01
        )
        data = test_client.post("/api/v1/query", json={"question": "Random?"}).json()
        assert data["is_in_scope"] is False


class TestSession:
    def test_clear_returns_200(self, test_client):
        r = test_client.post("/api/v1/session/clear", json={"session_id": "s1"})
        assert r.status_code == 200
