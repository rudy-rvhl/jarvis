"""Central configuration for Moto-J.A.R.V.I.S.

Every tunable lives here so the rest of the codebase never touches
``os.environ`` directly. As J.A.R.V.I.S. would put it: "A tidy configuration
is a tidy mind, Sir."
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # .env support is a convenience, not a requirement
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class VisionConfig:
    camera_index: int = int(_env("CAMERA_INDEX", "0"))
    frame_width: int = 1280
    frame_height: int = 720
    target_fps: float = 15.0          # detection FPS, not capture FPS
    yolo_model: str = "yolov8n.pt"    # swap for a custom moto-parts checkpoint
    confidence_threshold: float = 0.45


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 22_050          # librosa's native rate — plenty for engines
    chunk_seconds: float = 0.5         # capture granularity
    analysis_window_seconds: float = 5.0  # rolling window fed to diagnostics
    device_index: int | None = (
        int(_env("MIC_DEVICE_INDEX")) if _env("MIC_DEVICE_INDEX") else None
    )
    n_mels: int = 128
    n_fft: int = 2048


@dataclass(frozen=True)
class SpeechConfig:
    vad_aggressiveness: int = 2        # 0 (lenient) … 3 (strict) — garages are loud
    vad_sample_rate: int = 16_000      # webrtcvad only accepts 8/16/32/48 kHz
    whisper_model: str = "base.en"
    elevenlabs_api_key: str = _env("ELEVENLABS_API_KEY")
    elevenlabs_voice_id: str = _env("ELEVENLABS_VOICE_ID", "onwK4e9ZLuTAKqWW03F9")
    elevenlabs_model: str = "eleven_turbo_v2_5"  # lowest latency tier


@dataclass(frozen=True)
class PersonaConfig:
    anthropic_api_key: str = _env("ANTHROPIC_API_KEY")
    model: str = "claude-opus-4-8"
    max_tokens: int = 2048             # spoken replies should be brisk, not essays
    user_title: str = _env("USER_TITLE", "Sir")
    # Multi-day memory lives here — one JSON per project ("the garage ledger")
    memory_dir: Path = Path.home() / ".moto_jarvis" / "garage"


@dataclass(frozen=True)
class RagConfig:
    specs_dir: Path = Path(__file__).resolve().parent.parent / "data" / "specs"
    chroma_dir: Path = Path.home() / ".moto_jarvis" / "chroma"
    top_k: int = 4


@dataclass(frozen=True)
class Config:
    vision: VisionConfig = field(default_factory=VisionConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    speech: SpeechConfig = field(default_factory=SpeechConfig)
    persona: PersonaConfig = field(default_factory=PersonaConfig)
    rag: RagConfig = field(default_factory=RagConfig)
    hud_port: int = int(_env("HUD_PORT", "8720"))


CONFIG = Config()
