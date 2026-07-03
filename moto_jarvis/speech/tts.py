"""Text-to-speech — the voice of a very sophisticated British AI butler.

The voice is delivered to the **HUD**, not the server's speakers: each
completed sentence is synthesised to MP3 (ElevenLabs) and broadcast to every
connected browser as a ``speech`` event, so J.A.R.V.I.S. speaks from your
phone in the garage, not from a laptop two rooms away.

Latency trick: we buffer Claude's token stream into sentences and synthesise
each the moment it completes — audio for sentence one plays while sentence
three is still being written.

No ElevenLabs key? We emit ``speech_fallback`` events instead and the browser
uses its built-in speech synthesis with a British male voice — less cinematic,
still unmistakably the butler.

A note on THE voice: Paul Bettany's actual J.A.R.V.I.S. voice is not
licensable. The closest legal approximation is a refined, measured British
male voice — the default voice ID in config ("Daniel") is a good start, and
any J.A.R.V.I.S.-style voice from the ElevenLabs voice library can be dropped
into ELEVENLABS_VOICE_ID.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
from collections.abc import Awaitable, Callable

from ..config import CONFIG

log = logging.getLogger("jarvis.speech.tts")

_SENTENCE_END = re.compile(r"([.!?…]['\")\]]?\s)")
_DIRECTIVE = re.compile(r"^\s*FOCUS\[[^\]]*\]\s*$")

Emit = Callable[[dict], Awaitable[None]]


class ButlerVoice:
    """Sentence-buffered streaming TTS, delivered to HUD clients."""

    def __init__(self) -> None:
        self._client = None
        cfg = CONFIG.speech
        if cfg.elevenlabs_api_key:
            try:
                from elevenlabs.client import ElevenLabs

                self._client = ElevenLabs(api_key=cfg.elevenlabs_api_key)
                log.info("Voice online — received pronunciation, naturally.")
            except ImportError:
                log.warning("elevenlabs package not installed — falling back to "
                            "the browser's built-in British voice.")
        else:
            log.info("No ELEVENLABS_API_KEY — using the browser's built-in "
                     "British voice as understudy.")

    @property
    def enabled(self) -> bool:
        """True when premium (ElevenLabs) synthesis is available."""
        return self._client is not None

    # -------------------------------------------------------------- speaking
    async def speak_stream(self, token_iter, emit: Emit) -> None:
        """Consume an async token stream; emit one speech event per sentence."""
        buffer = ""
        async for token in token_iter:
            buffer += token
            while True:
                m = _SENTENCE_END.search(buffer)
                if not m:
                    break
                sentence, buffer = buffer[: m.end()], buffer[m.end():]
                await self._speak(sentence.strip(), emit)
        await self._speak(buffer.strip(), emit)

    async def _speak(self, text: str, emit: Emit) -> None:
        # Drop HUD control directives (FOCUS[...]) — they are seen, not heard.
        text = "\n".join(
            l for l in text.splitlines() if l.strip() and not _DIRECTIVE.match(l)
        ).strip()
        if not text:
            return

        if self._client is None:
            # Browser-side fallback: ship the text, let speechSynthesis speak
            await emit({"type": "speech_fallback", "text": text})
            return

        loop = asyncio.get_running_loop()
        cfg = CONFIG.speech

        def _synthesize() -> bytes:
            chunks = self._client.text_to_speech.convert(
                voice_id=cfg.elevenlabs_voice_id,
                model_id=cfg.elevenlabs_model,
                text=text,
                voice_settings={
                    "stability": 0.55,        # composed, unflappable
                    "similarity_boost": 0.8,
                    "style": 0.25,            # a hint of dry amusement
                },
            )
            return b"".join(chunks)

        try:
            mp3 = await loop.run_in_executor(None, _synthesize)
            await emit({
                "type": "speech",
                "audio": base64.b64encode(mp3).decode(),
                "text": text,
            })
        except Exception as exc:
            log.warning("TTS hiccup (%s) — falling back to the browser voice.", exc)
            await emit({"type": "speech_fallback", "text": text})
