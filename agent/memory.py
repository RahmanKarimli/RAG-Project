import logging
from threading import Lock

from langchain_core.chat_history import InMemoryChatMessageHistory

logger = logging.getLogger(__name__)

_session_store: dict[str, InMemoryChatMessageHistory] = {}
_store_lock = Lock()


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    with _store_lock:
        if session_id not in _session_store:
            _session_store[session_id] = InMemoryChatMessageHistory()
            logger.debug("Created new history for session '%s'.", session_id)
    return _session_store[session_id]


class MemoryManager:
    @staticmethod
    def clear(session_id: str) -> None:
        with _store_lock:
            if session_id in _session_store:
                del _session_store[session_id]
                logger.info("Memory cleared for session '%s'.", session_id)

    @staticmethod
    def list_sessions() -> list[str]:
        with _store_lock:
            return list(_session_store.keys())
