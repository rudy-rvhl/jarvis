"""Speech-to-text via a locally-run Whisper model.

Whisper runs in a thread-pool executor so transcription never blocks the
asyncio loop (the vision and audio pipelines keep flowing while we decode).
"""

from __future__ import annotations

import asyncio
import logging

import numpy as np

from ..config import CONFIG

log = logging.getLogger("jarvis.speech.stt")


class Transcriber:
    """Lazy-loaded Whisper wrapper with an async interface."""

    def __init__(self) -> None:
        self._model = None
        self._unavailable = False

    def _ensure_model(self):
        if self._model is None and not self._unavailable:
            try:
                import whisper

                log.info("Loading Whisper '%s'… one moment, Sir.",
                         CONFIG.speech.whisper_model)
                self._model = whisper.load_model(CONFIG.speech.whisper_model)
            except Exception as exc:
                self._unavailable = True
                log.warning("Whisper unavailable (%s) — voice input disabled; "
                            "the text console remains at your service.", exc)
        return self._model

    async def transcribe_pcm(self, pcm16: bytes, sample_rate: int = 16_000) -> str:
        """Transcribe 16-bit mono PCM bytes to text."""
        model = self._ensure_model()
        if model is None:
            return ""
        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        if sample_rate != 16_000:
            # Whisper expects 16 kHz — cheap linear resample suffices for speech
            idx = np.linspace(0, len(audio) - 1, int(len(audio) * 16_000 / sample_rate))
            audio = np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None, lambda: model.transcribe(audio, language="en", fp16=False)
        )
        text = result.get("text", "").strip()
        log.info("Heard: %r", text)
        return text
