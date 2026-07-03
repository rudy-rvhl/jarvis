"""Live engine-audio capture into a rolling ring buffer.

The microphone callback runs on sounddevice's audio thread and only ever
appends to a numpy ring buffer — all analysis happens elsewhere, on demand,
via :meth:`EngineListener.snapshot`. This keeps the capture path allocation-
free and dropout-resistant even while Whisper or YOLO are hammering the CPU.

"I'm always listening, Sir. Professionally, not creepily."
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from ..config import CONFIG

log = logging.getLogger("jarvis.audio")


class EngineListener:
    """Continuously captures mono audio into a fixed-size ring buffer."""

    def __init__(self) -> None:
        cfg = CONFIG.audio
        self._sr = cfg.sample_rate
        self._buffer_len = int(cfg.analysis_window_seconds * self._sr)
        self._ring = np.zeros(self._buffer_len, dtype=np.float32)
        self._write_pos = 0
        self._lock = threading.Lock()
        self._stream = None
        self._simulated = False

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        try:
            import sounddevice as sd

            self._stream = sd.InputStream(
                samplerate=self._sr,
                channels=1,
                dtype="float32",
                device=CONFIG.audio.device_index,
                blocksize=int(CONFIG.audio.chunk_seconds * self._sr),
                callback=self._on_audio,
            )
            self._stream.start()
            log.info("Microphone online at %d Hz. All ears, Sir.", self._sr)
        except Exception as exc:
            self._simulated = True
            log.warning(
                "Microphone unavailable (%s). Audio running in simulation mode — "
                "synthesising a plausibly grumpy engine.", exc
            )

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    # -------------------------------------------------------- capture thread
    def _on_audio(self, indata, frames, time_info, status) -> None:
        """sounddevice callback — keep it tiny; the audio thread is sacred."""
        if status:
            log.debug("Audio stream status: %s", status)
        mono = indata[:, 0]
        with self._lock:
            n = len(mono)
            end = self._write_pos + n
            if end <= self._buffer_len:
                self._ring[self._write_pos:end] = mono
            else:  # wrap around
                split = self._buffer_len - self._write_pos
                self._ring[self._write_pos:] = mono[:split]
                self._ring[:n - split] = mono[split:]
            self._write_pos = end % self._buffer_len

    # --------------------------------------------------------- remote ingest
    def ingest(self, samples: np.ndarray, sr: int) -> None:
        """Write externally captured audio (e.g. a phone's microphone streamed
        over WebSocket) into the ring, resampling to our analysis rate.

        Once remote audio arrives it supersedes both the local stream and the
        simulation — the phone held next to the engine is the better ear.
        """
        if self._stream is not None:
            self.stop()  # phone sensors take over; avoid interleaved writes
        self._simulated = False
        if sr != self._sr and len(samples) > 1:
            idx = np.linspace(0, len(samples) - 1, int(len(samples) * self._sr / sr))
            samples = np.interp(idx, np.arange(len(samples)), samples)
        self._on_audio(samples.astype(np.float32).reshape(-1, 1), len(samples), None, None)

    # ---------------------------------------------------------------- access
    def snapshot(self) -> np.ndarray:
        """Return the last N seconds of audio, oldest sample first."""
        if self._simulated:
            return self._simulate()
        with self._lock:
            return np.concatenate(
                (self._ring[self._write_pos:], self._ring[:self._write_pos])
            ).copy()

    @property
    def sample_rate(self) -> int:
        return self._sr

    # ------------------------------------------------------------- simulation
    def _simulate(self) -> np.ndarray:
        """A synthetic 4-stroke idle with a hint of valve tick — for demos."""
        t = np.arange(self._buffer_len) / self._sr
        rpm = 1200 + 120 * np.sin(2 * np.pi * 0.4 * (time.time() % 60))  # wandering idle
        firing_hz = rpm / 60 / 2  # 4-stroke: one power stroke per 2 revs per cyl
        sig = 0.4 * np.sin(2 * np.pi * firing_hz * 4 * t)          # firing fundamental
        sig += 0.15 * np.sin(2 * np.pi * firing_hz * 8 * t)        # harmonic
        # A metallic tick at ~8 Hz: worn valve clearance, our demo villain
        tick = (np.sin(2 * np.pi * 8 * t) > 0.995).astype(np.float32)
        sig += 0.3 * tick * np.random.randn(self._buffer_len).astype(np.float32)
        sig += 0.05 * np.random.randn(self._buffer_len).astype(np.float32)  # garage noise
        return sig.astype(np.float32)
