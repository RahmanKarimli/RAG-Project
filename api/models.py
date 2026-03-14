from typing import List, Optional

from pydantic import BaseModel, Field, field_validator



class IngestRequest(BaseModel):
    directory: Optional[str] = Field(
        default=None,
        description="Path to a directory of documents to ingest.",
        examples=["./docs"],
    )
    text: Optional[str] = Field(
        default=None,
        description="Raw text to ingest directly (alternative to a file path).",
    )
    source_label: str = Field(
        default="inline",
        description="Label applied as source metadata when ingesting raw text.",
    )

    @field_validator("directory", "text", mode="before")
    @classmethod
    def at_least_one_field(cls, v, info):
        return v

    def model_post_init(self, __context) -> None:
        if not self.directory and not self.text:
            raise ValueError("Provide either 'directory' or 'text'.")


class IngestResponse(BaseModel):
    chunks_indexed: int = Field(description="Number of chunks stored in the vector DB.")
    message: str


class QueryRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="The user's question.",
        examples=["What are the key findings of the report?"],
    )
    session_id: str = Field(
        default="default",
        description=(
            "Identifies a conversation session. "
            "Use the same ID across turns to maintain memory."
        ),
    )


class SourceDocument(BaseModel):
    file_name: str
    source: str
    chunk_index: int
    page: Optional[int] = None
    snippet: str = Field(description="First 200 characters of the chunk.")


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceDocument]
    is_in_scope: bool
    session_id: str


class VoiceRoomRequest(BaseModel):
    room_name: str = Field(
        default="rag-voice-room",
        description="LiveKit room the client should join.",
    )
    participant_name: str = Field(
        default="user",
        description="Display name for the human participant.",
    )


class VoiceRoomResponse(BaseModel):
    token: str = Field(description="LiveKit JWT access token for the client.")
    room_name: str
    livekit_url: str


class ClearSessionRequest(BaseModel):
    session_id: str


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
