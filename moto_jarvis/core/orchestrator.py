"""The Orchestrator — where all the senses meet the mind.

One asyncio event loop runs four cooperating tasks:

* ``_vision_loop``   — grabs camera frames, runs detection + fault heuristics,
                       renders the AR overlay, publishes JPEG frames + findings.
* ``_audio_loop``    — periodically snapshots the engine ring buffer and runs
                       acoustic diagnostics.
* ``handle_utterance`` — invoked by the server whenever the user speaks/types;
                       assembles sensor context + RAG excerpts, streams Claude's
                       reply to the HUD and (concurrently) to the TTS voice.
* Broadcasting       — every artefact is pushed to HUD clients over WebSocket
                       via an injected ``broadcast`` coroutine.

The orchestrator holds the *latest* state, never queues of history: sensor
data is perishable, and J.A.R.V.I.S. should always comment on what the bike
is doing *now*.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from collections.abc import Awaitable, Callable

import numpy as np

from ..audio.acoustic_diagnostics import AcousticDiagnostics
from ..audio.engine_listener import EngineListener
from ..config import CONFIG
from ..persona.jarvis import Jarvis
from ..rag.knowledge_base import KnowledgeBase
from ..speech.stt import Transcriber
from ..speech.tts import ButlerVoice
from ..vision import ar_overlay, fault_detector
from ..vision.component_detector import ComponentDetector

log = logging.getLogger("jarvis.core")

Broadcast = Callable[[dict], Awaitable[None]]


class Orchestrator:
    def __init__(self, broadcast: Broadcast) -> None:
        self._broadcast = broadcast

        # The senses
        self.detector = ComponentDetector()
        self.listener = EngineListener()
        self.diagnostics = AcousticDiagnostics()
        # The mind
        self.jarvis = Jarvis()
        self.kb = KnowledgeBase()
        # The mouth & ears
        self.voice = ButlerVoice()
        self.transcriber = Transcriber()

        # Latest world state (perishable — always overwritten, never queued)
        self.latest_vision: dict | None = None
        self.latest_audio: dict | None = None
        self._camera = None
        self._responding = asyncio.Lock()  # one reply at a time, Sir

        # Remote sensors (phone camera/mic streamed over WebSocket). A fresh
        # remote frame supersedes the local camera; remote audio supersedes
        # the local microphone (see EngineListener.ingest).
        self._remote_frame: np.ndarray | None = None
        self._remote_frame_ts: float = 0.0
        self._warned_no_cv2 = False

    REMOTE_FRESHNESS_S = 2.0  # a phone feed older than this is considered gone

    # ------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        self.listener.start()
        self._open_camera()
        asyncio.create_task(self._vision_loop(), name="vision")
        asyncio.create_task(self._audio_loop(), name="audio")
        log.info("All systems online. Awaiting your instructions.")
        await self._broadcast({
            "type": "status",
            "text": "All systems online. Awaiting your instructions, "
                    f"{CONFIG.persona.user_title}.",
        })

    def _open_camera(self) -> None:
        try:
            import cv2

            cam = cv2.VideoCapture(CONFIG.vision.camera_index)
            if cam.isOpened():
                cam.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG.vision.frame_width)
                cam.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG.vision.frame_height)
                self._camera = cam
                log.info("Camera %d online.", CONFIG.vision.camera_index)
                return
        except ImportError:
            pass
        log.warning("No camera — vision runs on a synthetic test card.")

    # ------------------------------------------------------------ vision task
    async def _vision_loop(self) -> None:
        interval = 1.0 / CONFIG.vision.target_fps
        while True:
            t0 = time.monotonic()
            frame = self._grab_frame()

            # Heavy CV work off the event loop
            analysis = await asyncio.to_thread(self.detector.analyze, frame)
            faults = await asyncio.to_thread(
                fault_detector.run_all, frame, analysis.detections
            )
            self.latest_vision = {**analysis.to_dict(), "faults": faults}

            # AR compositing + JPEG for the HUD
            rendered = ar_overlay.render(
                frame, analysis.detections, faults, self.jarvis.focus_label
            )
            jpeg_b64 = self._encode_jpeg(rendered)

            await self._broadcast({
                "type": "vision",
                "frame": jpeg_b64,                # may be None in simulation
                "detections": [d.to_dict() for d in analysis.detections],
                "faults": faults,
                "bike_identity": analysis.bike_identity,
                "focus": self.jarvis.focus_label,
            })
            await asyncio.sleep(max(0.0, interval - (time.monotonic() - t0)))

    def _grab_frame(self) -> np.ndarray:
        # A live phone feed is the preferred set of eyes
        if (
            self._remote_frame is not None
            and time.time() - self._remote_frame_ts < self.REMOTE_FRESHNESS_S
        ):
            return self._remote_frame
        if self._camera is not None:
            ok, frame = self._camera.read()
            if ok:
                return frame
        # Synthetic near-black test card so downstream code always has pixels
        return np.full(
            (CONFIG.vision.frame_height, CONFIG.vision.frame_width, 3),
            12, dtype=np.uint8,
        )

    @staticmethod
    def _encode_jpeg(frame: np.ndarray) -> str | None:
        try:
            import cv2

            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            return base64.b64encode(buf).decode() if ok else None
        except ImportError:
            return None

    # ------------------------------------------------------------- audio task
    async def _audio_loop(self) -> None:
        while True:
            snapshot = self.listener.snapshot()
            identity = (self.latest_vision or {}).get("bike_identity")
            diagnosis = await asyncio.to_thread(
                self.diagnostics.diagnose, snapshot, identity
            )
            self.latest_audio = diagnosis
            await self._broadcast({"type": "audio", **diagnosis})
            await asyncio.sleep(2.0)  # a fresh acoustic opinion every 2 s

    # --------------------------------------------------------- conversations
    async def handle_utterance(self, text: str) -> None:
        """User said (or typed) something — marshal the full context and reply."""
        async with self._responding:
            identity = (self.latest_vision or {}).get("bike_identity")
            excerpts = self.kb.retrieve(identity, text)

            await self._broadcast({"type": "user_said", "text": text})
            await self._broadcast({"type": "jarvis_start"})

            # Fan the token stream out to BOTH the HUD text and the voice
            # without letting the slower consumer throttle the faster one.
            # The voice always runs: ElevenLabs MP3 when available, otherwise
            # speech_fallback events for the browser's built-in synthesis.
            # Directive stripping happens sentence-wise inside the voice —
            # tokens can split FOCUS[...] across boundaries.
            speak_queue: asyncio.Queue[str | None] = asyncio.Queue()

            async def _speak_feed():
                while True:
                    tok = await speak_queue.get()
                    if tok is None:
                        return
                    yield tok

            speaker = asyncio.create_task(
                self.voice.speak_stream(_speak_feed(), self._broadcast)
            )

            try:
                async for token in self.jarvis.respond(
                    text,
                    vision=self.latest_vision,
                    audio=self.latest_audio,
                    manual_excerpts=excerpts,
                ):
                    await self._broadcast({"type": "jarvis_token", "text": token})
                    await speak_queue.put(token)
            finally:
                await speak_queue.put(None)
                await speaker
                await self._broadcast(
                    {"type": "jarvis_done", "focus": self.jarvis.focus_label}
                )

    async def handle_voice_pcm(self, pcm16: bytes, sample_rate: int = 16_000) -> None:
        """A complete utterance arrived (VAD-gated mic, or phone hold-to-talk)."""
        text = await self.transcriber.transcribe_pcm(pcm16, sample_rate)
        if text:
            await self.handle_utterance(text)

    # --------------------------------------------------------- remote sensors
    def ingest_remote_frame(self, jpeg_b64: str) -> None:
        """A camera frame streamed from the phone HUD. Decoded synchronously —
        a 640-px JPEG decodes in ~1 ms, well under our frame budget."""
        try:
            import cv2
        except ImportError:
            if not self._warned_no_cv2:
                self._warned_no_cv2 = True
                log.warning("Phone camera frames received but opencv-python is "
                            "not installed — unable to decode them, Sir.")
            return
        try:
            buf = np.frombuffer(base64.b64decode(jpeg_b64), np.uint8)
            frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if frame is not None:
                self._remote_frame = frame
                self._remote_frame_ts = time.time()
        except Exception as exc:
            log.debug("Undecodable remote frame: %s", exc)

    def ingest_remote_audio(self, pcm_b64: str, sample_rate: int) -> None:
        """Continuous engine audio (16-bit PCM) streamed from the phone mic."""
        try:
            pcm = np.frombuffer(base64.b64decode(pcm_b64), dtype=np.int16)
            self.listener.ingest(pcm.astype(np.float32) / 32768.0, sample_rate)
        except Exception as exc:
            log.debug("Undecodable remote audio: %s", exc)
