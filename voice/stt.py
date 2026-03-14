import io
import logging
from pathlib import Path
from typing import Union

from config import get_settings

logger = logging.getLogger(__name__)


class SpeechToText:
    def __init__(self, provider: str | None = None) -> None:
        settings = get_settings()
        self._provider = provider or settings.stt_provider
        self._settings = settings

    async def transcribe_bytes(
        self,
        audio_bytes: bytes,
        mime_type: str = "audio/webm",
    ) -> str:
        if self._provider == "deepgram":
            return await self._transcribe_deepgram(audio_bytes, mime_type)
        if self._provider == "openai_whisper":
            return await self._transcribe_whisper(audio_bytes, mime_type)
        raise ValueError(f"Unknown STT provider: '{self._provider}'")

    async def transcribe_file(self, file_path: Union[str, Path]) -> str:
        path = Path(file_path)
        return await self.transcribe_bytes(path.read_bytes(), _infer_mime(path.suffix))

    async def _transcribe_deepgram(self, audio_bytes: bytes, mime_type: str) -> str:
        try:
            from deepgram import DeepgramClient, PrerecordedOptions

            client = DeepgramClient(self._settings.deepgram_api_key)
            options = PrerecordedOptions(
                model="nova-3",
                smart_format=True,
                punctuate=True,
                language="en-US",
            )
            payload: dict = {"buffer": audio_bytes, "mimetype": mime_type}
            response = await client.listen.asyncprerecorded.v("1").transcribe_file(
                payload, options
            )
            transcript: str = (
                response.results.channels[0].alternatives[0].transcript
            )
            logger.debug("Deepgram transcript: %.60s", transcript)
            return transcript
        except Exception as exc:
            logger.error("Deepgram STT error: %s", exc)
            return ""

    async def _transcribe_whisper(self, audio_bytes: bytes, mime_type: str) -> str:
        try:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key=self._settings.openai_api_key)
            audio_file = io.BytesIO(audio_bytes)
            audio_file.name = f"audio.{_ext_from_mime(mime_type)}"

            response = await client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language="en",
            )
            logger.debug("Whisper transcript: %.60s", response.text)
            return response.text
        except Exception as exc:
            logger.error("Whisper STT error: %s", exc)
            return ""


def _infer_mime(suffix: str) -> str:
    return {
        ".wav": "audio/wav", ".mp3": "audio/mpeg",
        ".webm": "audio/webm", ".ogg": "audio/ogg", ".flac": "audio/flac",
    }.get(suffix.lower(), "audio/webm")


def _ext_from_mime(mime: str) -> str:
    return {
        "audio/wav": "wav", "audio/mpeg": "mp3",
        "audio/webm": "webm", "audio/ogg": "ogg", "audio/flac": "flac",
    }.get(mime, "webm")
