"""Voice-activity detection — knowing when the human is speaking.

webrtcvad classifies 10/20/30 ms PCM frames as speech/non-speech. We wrap it
in a small state machine with hangover, so a breath between words doesn't cut
the utterance, and an utterance ends only after ~600 ms of sustained silence.

The garage is an adversarial acoustic environment (a running engine IS the
signal for one pipeline and the noise for this one), hence the configurable
aggressiveness and the generous hangover.
"""

from __future__ import annotations

import logging
from collections import deque

from ..config import CONFIG

try:
    import webrtcvad

    _HAS_VAD = True
except ImportError:
    _HAS_VAD = False

log = logging.getLogger("jarvis.speech.vad")

FRAME_MS = 30
HANGOVER_MS = 600           # silence needed to close an utterance
MIN_UTTERANCE_MS = 300      # ignore coughs and socket-wrench clatter


class VoiceGate:
    """Feed 16-bit mono PCM frames; get back complete utterances.

    >>> gate = VoiceGate()
    >>> for frame in mic_frames:          # bytes, 30 ms @ 16 kHz, 16-bit mono
    ...     utterance = gate.process(frame)
    ...     if utterance is not None:     # bytes of the full utterance
    ...         transcribe(utterance)
    """

    def __init__(self) -> None:
        self._sr = CONFIG.speech.vad_sample_rate
        self._vad = webrtcvad.Vad(CONFIG.speech.vad_aggressiveness) if _HAS_VAD else None
        self._frames_per_hangover = HANGOVER_MS // FRAME_MS
        self._collecting = False
        self._silence_count = 0
        self._buffer: list[bytes] = []
        # Pre-roll: keep a few frames before speech onset so we don't clip
        # the first syllable of "Jarvis…"
        self._preroll: deque[bytes] = deque(maxlen=5)

    def process(self, frame: bytes) -> bytes | None:
        """Consume one 30 ms frame; return a finished utterance or None."""
        if self._vad is None:
            return None  # no VAD installed — push-to-talk handles input instead

        is_speech = self._vad.is_speech(frame, self._sr)

        if not self._collecting:
            self._preroll.append(frame)
            if is_speech:
                self._collecting = True
                self._silence_count = 0
                self._buffer = list(self._preroll)
            return None

        self._buffer.append(frame)
        if is_speech:
            self._silence_count = 0
            return None

        self._silence_count += 1
        if self._silence_count < self._frames_per_hangover:
            return None

        # Utterance closed — reset and emit (if long enough to be words)
        utterance = b"".join(self._buffer)
        self._collecting = False
        self._buffer = []
        self._preroll.clear()
        min_bytes = int(self._sr * 2 * MIN_UTTERANCE_MS / 1000)
        if len(utterance) < min_bytes:
            log.debug("Discarded %d-byte non-utterance (dropped spanner, likely).",
                      len(utterance))
            return None
        return utterance
