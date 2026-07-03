"""Text-to-speech — the voice of a very sophisticated British butler.

ElevenLabs' streaming endpoint gives us audio for the first sentence while
Claude is still composing the last one. We buffer the LLM token stream into
sentence-sized chunks and synthesise each as it completes, which keeps
perceived latency close to zero.

No API key? We degrade to silent mode: the HUD still shows the text, and
J.A.R.V.I.S. suffers his muteness with dignity.
"""

from __future__ import annotations

import asyncio
import logging
import re

from ..config import CONFIG

log = logging.getLogger("jarvis.speech.tts")

_SENTENCE_END = re.compile(r"([.!?…]['\")\]]?\s)")


class ButlerVoice:
    """Sentence-buffered streaming TTS."""

    def __init__(self) -> None:
        self._client = None
        cfg = CONFIG.speech
        if cfg.elevenlabs_api_key:
            try:
                from elevenlabs.client import ElevenLabs

                self._client = ElevenLabs(api_key=cfg.elevenlabs_api_key)
                log.info("Voice online — received pronunciation, naturally.")
            except ImportError:
                log.warning("elevenlabs package not installed — voice disabled.")
        else:
            log.info("No ELEVENLABS_API_KEY — running in silent-butler mode.")

    @property
    def enabled(self) -> bool:
        return self._client is not None

    # -------------------------------------------------------------- speaking
    async def speak_stream(self, token_iter) -> None:
        """Consume an async token stream; speak sentence by sentence."""
        buffer = ""
        async for token in token_iter:
            buffer += token
            # Flush every complete sentence as soon as it lands
            while True:
                m = _SENTENCE_END.search(buffer)
                if not m:
                    break
                sentence, buffer = buffer[: m.end()], buffer[m.end():]
                await self._speak(sentence.strip())
        if buffer.strip():
            await self._speak(buffer.strip())

    async def _speak(self, text: str) -> None:
        if not text or self._client is None:
            return
        cfg = CONFIG.speech
        loop = asyncio.get_running_loop()

        def _synthesize_and_play() -> None:
            # convert() returns an iterator of MP3 chunks; `play` handles
            # buffering to the default output device.
            audio = self._client.text_to_speech.convert(
                voice_id=cfg.elevenlabs_voice_id,
                model_id=cfg.elevenlabs_model,
                text=text,
                voice_settings={
                    "stability": 0.55,        # composed, unflappable
                    "similarity_boost": 0.8,
                    "style": 0.25,            # a hint of dry amusement
                },
            )
            from elevenlabs import play

            play(audio)

        try:
            await loop.run_in_executor(None, _synthesize_and_play)
        except Exception as exc:
            log.warning("TTS hiccup (%s) — continuing in text.", exc)
