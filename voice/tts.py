import logging

from config import get_settings

logger = logging.getLogger(__name__)

_DEFAULT_VOICES = {
    "openai_tts": "alloy",
    "elevenlabs": "Rachel",
}


class TextToSpeech:
    def __init__(
        self,
        provider: str | None = None,
        voice: str | None = None,
    ) -> None:
        settings = get_settings()
        self._provider = provider or settings.tts_provider
        self._voice = voice or _DEFAULT_VOICES.get(self._provider, "alloy")
        self._settings = settings

    async def synthesise(self, text: str) -> bytes:
        if not text.strip():
            return b""
        if self._provider == "openai_tts":
            return await self._synthesise_openai(text)
        if self._provider == "elevenlabs":
            return await self._synthesise_elevenlabs(text)
        raise ValueError(f"Unknown TTS provider: '{self._provider}'")

    async def _synthesise_openai(self, text: str) -> bytes:
        try:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key=self._settings.openai_api_key)
            response = await client.audio.speech.create(
                model="tts-1",
                voice=self._voice,
                input=text,
                response_format="mp3",
            )
            audio_bytes: bytes = response.content
            logger.debug("OpenAI TTS: %d bytes for %d chars", len(audio_bytes), len(text))
            return audio_bytes
        except Exception as exc:
            logger.error("OpenAI TTS error: %s", exc)
            return b""

    async def _synthesise_elevenlabs(self, text: str) -> bytes:
        try:
            from elevenlabs.client import AsyncElevenLabs

            client = AsyncElevenLabs(api_key=self._settings.elevenlabs_api_key)
            audio_chunks: list[bytes] = []
            async for chunk in client.text_to_speech.convert(
                voice_id=self._voice,
                text=text,
                model_id="eleven_multilingual_v2",
                output_format="mp3_44100_128",
            ):
                audio_chunks.append(chunk)
            audio_bytes = b"".join(audio_chunks)
            logger.debug("ElevenLabs TTS: %d bytes for %d chars", len(audio_bytes), len(text))
            return audio_bytes
        except Exception as exc:
            logger.error("ElevenLabs TTS error: %s", exc)
            return b""
