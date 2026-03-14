import logging
from dataclasses import dataclass

from config import get_settings
from retrieval.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)

_OUT_OF_SCOPE_RESPONSE = (
    "I'm sorry, I can only answer questions based on the documents that have "
    "been loaded into the system. Your question appears to be outside the "
    "scope of the available knowledge base. Please try rephrasing or ask "
    "about a topic covered in the provided documents."
)


@dataclass
class GuardrailResult:
    is_in_scope: bool
    best_score: float
    refusal_message: str | None = None


class Guardrails:
    def __init__(
        self,
        vector_store: VectorStoreManager,
        threshold: float | None = None,
    ) -> None:
        settings = get_settings()
        self._store = vector_store
        self._threshold = threshold if threshold is not None else settings.similarity_score_threshold

    def check(self, query: str) -> GuardrailResult:
        try:
            results = self._store.similarity_search_with_score(query, top_k=1)
        except Exception as exc:
            logger.warning("Guardrail check failed (store error): %s", exc)
            return GuardrailResult(is_in_scope=True, best_score=0.0)

        if not results:
            logger.info("Guardrail: no documents indexed - treating as out-of-scope.")
            return GuardrailResult(
                is_in_scope=False,
                best_score=0.0,
                refusal_message=_OUT_OF_SCOPE_RESPONSE,
            )

        _doc, best_score = results[0]
        in_scope = best_score >= self._threshold

        logger.debug(
            "Guardrail score=%.4f threshold=%.4f in_scope=%s",
            best_score,
            self._threshold,
            in_scope,
        )

        if not in_scope:
            return GuardrailResult(
                is_in_scope=False,
                best_score=best_score,
                refusal_message=_OUT_OF_SCOPE_RESPONSE,
            )

        return GuardrailResult(is_in_scope=True, best_score=best_score)
