import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, RunContext, WorkerOptions, cli, function_tool
from livekit.plugins.deepgram import STT
from livekit.plugins.openai import LLM, TTS

from config import get_settings

logger = logging.getLogger(__name__)

# server = AgentServer()

# @server.rtc_session(agent_name="rag-document-agent")
async def entrypoint(ctx: JobContext) -> None:
    settings = get_settings()

    await ctx.connect()
    logger.info("Agent connected to room '%s'.", ctx.room.name)

    from retrieval.vector_store import VectorStoreManager
    from agent.rag_chain import RAGChain

    vs = VectorStoreManager()
    rag = RAGChain(vector_store=vs)
    session_id = ctx.room.name

    @function_tool
    async def search_documents(context: RunContext, question: str) -> str:
        logger.info("[%s] RAG tool called: %.80s", session_id, question)
        result = rag.query(question, session_id=session_id)
        logger.info("[%s] RAG answer: %.80s", session_id, result.answer)
        return result.answer

    stt = STT(api_key=settings.deepgram_api_key)
    llm = LLM(
        api_key=settings.openai_api_key,
        model=settings.openai_chat_model,
    )
    tts = TTS(
        api_key=settings.openai_api_key,
        voice="alloy",
    )

    session = AgentSession(stt=stt, llm=llm, tts=tts)

    await session.start(
        room=ctx.room,
        agent=Agent(
            instructions=(
                "You are a helpful voice assistant that answers questions "
                "about documents. ALWAYS call the search_documents tool "
                "before answering any question. Never answer from memory."
            ),
            tools=[search_documents],
        ),
    )

    await session.generate_reply(
        instructions="Greet the user briefly and tell them they can ask questions about their documents."
    )


if __name__ == "__main__":
    settings = get_settings()
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            api_key=settings.livekit_api_key,
            api_secret=settings.livekit_api_secret,
            ws_url=settings.livekit_url,
            # agent_name="rag-document-agent",
        )
    )
