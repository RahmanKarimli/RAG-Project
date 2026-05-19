import logging
from dataclasses import dataclass, field
from typing import List

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

from agent.guardrails import Guardrails
from agent.memory import MemoryManager, get_session_history
from config import get_settings
from retrieval.vector_store import VectorStoreManager


logger = logging.getLogger(__name__)

_CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     """Given the chat history and the latest user question, rewrite it as a 
     standalone question that can be understood without the history. 
     Do NOT answer the question - only rephrase if needed, otherwise return it as-is.
     
     from now on I will give you questions which are my midterm questions that i should prepare. 
     I need you to give answers of them and give broad explanation for each of the questions. 
     Explain things on an examples. Give easy to understand simple explanations and also comprehensive.
     I will give questions and give a summary answer to them like i said.
     """),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

_QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     """You are a knowledgeable assistant that answers questions strictly based "
     on the provided document context.

     Rules:
     1. Only use information from the CONTEXT below.
     2. If the context lacks enough information, say so clearly.
     4. Never fabricate facts beyond the context.

     CONTEXT:
     {context}"""),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


def _build_llm() -> BaseChatModel:
    settings = get_settings()

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.openai_chat_model,
            api_key=settings.openai_api_key,
            temperature=0.1,
        )

    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=settings.gemini_chat_model,
            google_api_key=settings.google_api_key,
            temperature=0.1,
        )

    raise ValueError(f"Unknown LLM provider: '{settings.llm_provider}'")


@dataclass
class RAGResponse:
    answer: str
    sources: List[dict] = field(default_factory=list)
    is_in_scope: bool = True
    best_score: float = 0.0


class RAGChain:
    def __init__(
        self,
        vector_store: VectorStoreManager,
        guardrails: Guardrails | None = None,
        llm: BaseChatModel | None = None,
    ) -> None:
        self._store = vector_store
        self._guardrails = guardrails or Guardrails(vector_store)
        self._llm = llm or _build_llm()
        self._chain_with_history = self._build_chain()

    def _build_chain(self) -> RunnableWithMessageHistory:
        retriever = self._store.as_retriever()

        history_aware_retriever = create_history_aware_retriever(
            self._llm, retriever, _CONTEXTUALIZE_PROMPT
        )

        qa_chain = create_stuff_documents_chain(self._llm, _QA_PROMPT)

        rag_chain = create_retrieval_chain(history_aware_retriever, qa_chain)

        return RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )

    @staticmethod
    def _format_sources(source_docs: list[Document]) -> list[dict]:
        seen: set = set()
        sources = []
        for doc in source_docs:
            key = (
                doc.metadata.get("file_name", "unknown"),
                doc.metadata.get("chunk_index", 0),
            )
            if key in seen:
                continue
            seen.add(key)
            sources.append({
                "file_name": doc.metadata.get("file_name", "unknown"),
                "source": doc.metadata.get("source", ""),
                "chunk_index": doc.metadata.get("chunk_index", 0),
                "page": doc.metadata.get("page"),
                "snippet": doc.page_content[:200].strip(),
            })
        return sources

    def query(self, question: str, session_id: str = "default") -> RAGResponse:
        logger.info("[%s] Query: %.80s", session_id, question)

        guard = self._guardrails.check(question)
        if not guard.is_in_scope:
            logger.info("[%s] Blocked by guardrail (score=%.3f).", session_id, guard.best_score)
            return RAGResponse(
                answer=guard.refusal_message or "Out of scope.",
                is_in_scope=False,
                best_score=guard.best_score,
            )

        try:
            result = self._chain_with_history.invoke(
                {"input": question},
                config={"configurable": {"session_id": session_id}},
            )
        except Exception as exc:
            logger.exception("[%s] Chain error: %s", session_id, exc)
            return RAGResponse(
                answer="An error occurred while processing your question. Please try again.",
                best_score=guard.best_score,
            )

        answer: str = result.get("answer", "")
        source_docs: list[Document] = result.get("context", [])

        return RAGResponse(
            answer=answer,
            sources=self._format_sources(source_docs),
            is_in_scope=True,
            best_score=guard.best_score,
        )

    def clear_session(self, session_id: str) -> None:
        MemoryManager.clear(session_id)
        logger.info("Session '%s' cleared.", session_id)
