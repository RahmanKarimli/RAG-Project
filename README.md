# Voice-Enabled RAG System

A production-ready, voice-enabled Retrieval-Augmented Generation (RAG) system built with LangChain LCEL, FastAPI, and LiveKit. Ingest your documents, then ask questions verbally and receive cited, grounded answers spoken back in real time.

---

## Project Structure

```
voice-rag-system/
│
├── pyproject.toml               # Dependencies and pytest config (PEP 517)
├── .env.                        # Environment variable
├── config.py                     # Centralised pydantic-settings config (singleton)
├── main.py                      # FastAPI app factory + lifespan hooks
│
├── ingestion/                   # Document loading and splitting
│   ├── document_loader.py       # Loads PDF / TXT / Markdown → LangChain Documents
│   └── text_splitter.py         # RecursiveCharacterTextSplitter wrapper with metadata
│
├── retrieval/                   # Embeddings and vector store
│   ├── embeddings.py            # OpenAI / Gemini embedding factory (cached singleton)
│   └── vector_store.py          # ChromaDB / Milvus behind a uniform interface
│
├── agent/                       # LangChain LCEL pipeline
│   ├── memory.py                # InMemoryChatMessageHistory per session
│   ├── guardrails.py            # Similarity-score out-of-scope detection
│   └── rag_chain.py             # LCEL chain: history-aware retriever → LLM → citations
│
├── voice/                       # Real-time voice pipeline
│   ├── stt.py                   # Speech-to-Text: Deepgram Nova-3 / OpenAI Whisper
│   ├── tts.py                   # Text-to-Speech: OpenAI TTS / ElevenLabs
│   └── livekit_handler.py       # LiveKit Agents v1.x entrypoint + turn loop
│
├── api/                         # FastAPI layer
│   ├── models.py                # Pydantic v2 request / response schemas
│   └── routes.py                # All route handlers with dependency injection
│
└── tests/
    ├── conftest.py              # Shared fixtures, mocked LLM / vector store
    ├── test_ingestion.py        # DocumentLoader and DocumentSplitter unit tests
    ├── test_agent.py            # RAGChain, memory, and guardrail unit tests
    └── test_api.py              # FastAPI endpoint integration tests
```

---

## Architecture

### Text query flow

```
POST /api/v1/query
        │
        ▼
  Guardrails.check()          ← similarity score vs threshold
        │ in scope?
        ▼
  create_history_aware_retriever
        │  rewrites follow-up → standalone question using chat history
        ▼
  VectorStore MMR search      ← top-k chunks
        │
        ▼
  create_stuff_documents_chain
        │  context + history + question → LLM
        ▼
  RunnableWithMessageHistory  ← saves turn to InMemoryChatMessageHistory
        │
        ▼
  RAGResponse { answer, sources, is_in_scope, session_id }
```

### Voice flow

```
Browser mic
    │ WebRTC audio
    ▼
LiveKit Room
    │
    ▼
livekit-agents AgentSession
    │
    ├── STT plugin (Deepgram Nova-3 or Whisper)
    │       │ transcript text
    │       ▼
    │   RAGChain.query(transcript, session_id=room_name)
    │       │ answer text
    │       ▼
    └── TTS plugin (OpenAI TTS or ElevenLabs)
            │ audio
            ▼
        LiveKit Room → Browser speaker
```

### LCEL chain diagram

```
user question
      │
      ▼
 contextualize_prompt + chat_history + llm
      │  (rewrites follow-up into standalone question)
      ▼
 vector_store.as_retriever(search_type="mmr")
      │  top-k Document chunks
      ▼
 qa_prompt (system + chat_history + context + question)
      │
      ▼
 llm  →  answer with [Source: file, chunk N] citations
      │
      ▼
 RunnableWithMessageHistory saves (question, answer) to session
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API framework | FastAPI >= 0.135 |
| LLM orchestration | LangChain >= 1.2 (LCEL) |
| LLM providers | OpenAI GPT-4o-mini, Google Gemini 1.5 Flash |
| Embeddings | OpenAI `text-embedding-3-small`, Google `embedding-001` |
| Vector store | ChromaDB >= 0.6 (default), Milvus (optional) |
| Memory | `InMemoryChatMessageHistory` + `RunnableWithMessageHistory` |
| Voice platform | LiveKit Agents >= 1.4 |
| STT | Deepgram Nova-3 (SDK >= 6.x) or OpenAI Whisper |
| TTS | OpenAI TTS or ElevenLabs >= 1.50 |
| Config | pydantic-settings >= 2.7 |
| Testing | pytest >= 8.3 with mocked LLM / DB |

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/RahmanKarimli/RAG-Project.git
cd RAG-Project

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -e .
```

### 2. Configure

```bash
cp .env.example .env
# Fill in at minimum:
#   LLM_PROVIDER=openai
#   OPENAI_API_KEY=sk-...
```

### 3. Start the API server

```bash
uvicorn main:app --reload --port 8000
```

Swagger UI → **http://localhost:8000/docs**

### 4. Ingest documents

```bash
# Upload a single file
curl -X POST http://localhost:8000/api/v1/ingest/upload \
  -F "file=@/path/to/document.pdf"

# Ingest a local directory (server-side path)
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"directory": "./docs"}'

# Ingest raw text inline
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"text": "LangChain is a framework for LLM apps.", "source_label": "intro"}'
```

### 5. Ask questions (text)

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is LangChain?", "session_id": "my-session"}'
```

Response:
```json
{
  "answer": "LangChain is a framework for building LLM applications. [Source: intro, chunk 0]",
  "sources": [{ "file_name": "intro", "chunk_index": 0, "snippet": "LangChain is..." }],
  "is_in_scope": true,
  "session_id": "my-session"
}
```

### 6. Use the voice interface

**Start a local LiveKit server:**
```bash
docker run --rm -p 7880:7880 -p 7881:7881 \
  -e LIVEKIT_KEYS="devkey: devsecret" \
  livekit/livekit-server --dev
```

**Start the voice agent worker:**
```bash
python voice/livekit_handler.py
```

**Get a room token for your browser client:**
```bash
curl -X POST http://localhost:8000/api/v1/voice/token \
  -H "Content-Type: application/json" \
  -d '{"room_name": "rag-voice-room", "participant_name": "alice"}'
```

Use the returned token in any LiveKit-compatible client (e.g. LiveKit Meet or the JS SDK) to join the room and start speaking.

---

## API Reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Liveness probe |
| `POST` | `/api/v1/ingest` | Ingest a directory or inline text |
| `POST` | `/api/v1/ingest/upload` | Upload and ingest a file (PDF/TXT/MD) |
| `POST` | `/api/v1/query` | Conversational RAG query (text) |
| `POST` | `/api/v1/voice/token` | Issue a LiveKit JWT for a browser client |
| `POST` | `/api/v1/session/clear` | Wipe conversation memory for a session |

---

## Configuration Reference

All settings are read from environment variables or `.env`. See `.env.example` for the full list.

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `gemini` |
| `OPENAI_API_KEY` | — | Required when provider is `openai` |
| `GOOGLE_API_KEY` | — | Required when provider is `gemini` |
| `VECTOR_STORE_BACKEND` | `chroma` | `chroma` or `milvus` |
| `CHROMA_PERSIST_DIRECTORY` | `./chroma_db` | ChromaDB storage path |
| `CHUNK_SIZE` | `1000` | Target characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between consecutive chunks |
| `RETRIEVAL_TOP_K` | `5` | Chunks returned per query |
| `SIMILARITY_SCORE_THRESHOLD` | `0.30` | Below this score → out-of-scope refusal |
| `STT_PROVIDER` | `deepgram` | `deepgram` or `openai_whisper` |
| `TTS_PROVIDER` | `openai_tts` | `openai_tts` or `elevenlabs` |
| `LIVEKIT_URL` | `ws://localhost:7880` | LiveKit WebSocket URL |
| `LIVEKIT_API_KEY` | `devkey` | LiveKit server API key |
| `LIVEKIT_API_SECRET` | `devsecret` | LiveKit server API secret |

---

## Conversational Memory

Each `session_id` gets its own `InMemoryChatMessageHistory` instance managed by `RunnableWithMessageHistory`. Send the same `session_id` across turns to maintain context:

```bash
# Turn 1
curl -d '{"question": "What is LangChain?", "session_id": "alice"}' ...

# Turn 2 – agent remembers the previous answer
curl -d '{"question": "How does it handle memory?", "session_id": "alice"}' ...
```

Clear a session when the conversation ends:
```bash
curl -X POST /api/v1/session/clear -d '{"session_id": "alice"}'
```

---

## Guardrails

Every query is scored against the vector store before the LLM is called. If the best matching chunk scores below `SIMILARITY_SCORE_THRESHOLD`, the request is refused without consuming any LLM tokens:

```
score < threshold  →  "I can only answer questions based on the loaded documents..."
score >= threshold →  RAG pipeline proceeds normally
```

Tune the threshold in `.env`:
```env
SIMILARITY_SCORE_THRESHOLD=0.40   # stricter
SIMILARITY_SCORE_THRESHOLD=0.15   # more permissive
```

---

## Running Tests

```bash
# Full suite with coverage
pytest

# Single file
pytest tests/test_api.py -v

# Single test
pytest tests/test_ingestion.py::TestDocumentSplitter::test_splits_into_multiple_chunks -v
```

All LLM and database calls are mocked — no API keys required for the test suite.

---

## Switching Providers

**Switch to Gemini:**
```env
LLM_PROVIDER=gemini
GOOGLE_API_KEY=AIza...
```

**Switch to Milvus:**
```env
VECTOR_STORE_BACKEND=milvus
MILVUS_HOST=localhost
MILVUS_PORT=19530
```

**Switch STT/TTS:**
```env
STT_PROVIDER=openai_whisper
TTS_PROVIDER=elevenlabs
ELEVENLABS_API_KEY=...
```

No code changes required for any of the above — all routing is handled by the factories in `retrieval/embeddings.py`, `agent/rag_chain.py`, `voice/stt.py`, and `voice/tts.py`.

---

## Docker

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml .
RUN pip install -e .
COPY . .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
docker build -t voice-rag .
docker run -p 8000:8000 --env-file .env voice-rag
```