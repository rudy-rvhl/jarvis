# Moto-J.A.R.V.I.S.

> *"Good evening, Sir. Shall we see what's ailing the motorcycle today?"*

**Moto-J.A.R.V.I.S.** is a multi-modal AI motorcycle mechanic — a real-time,
voice-driven, camera-and-microphone-aware assistant with the persona of a
sophisticated British butler. It watches your bike through a camera, listens
to the engine through a microphone, cross-references OEM service manuals, and
talks you through every repair step while your hands are covered in grease.

---

## 1. System Architecture

```
                        ┌──────────────────────────────────────────────┐
                        │            THE  ORCHESTRATOR  (core)         │
                        │   asyncio event loop · state · task routing  │
                        └──────┬───────────┬───────────┬───────────┬───┘
                               │           │           │           │
              ┌────────────────┘           │           │           └───────────────┐
              ▼                            ▼           ▼                           ▼
   ┌─────────────────────┐   ┌──────────────────┐   ┌──────────────────┐   ┌──────────────────┐
   │  VISION PIPELINE    │   │  AUDIO PIPELINE  │   │  SPEECH PIPELINE │   │   RAG PIPELINE   │
   │  OpenCV capture     │   │  PyAudio stream  │   │  WebRTC VAD      │   │  Manual ingest   │
   │  YOLOv8 detection   │   │  Librosa DSP     │   │  Whisper STT     │   │  Embeddings      │
   │  Fault heuristics   │   │  Mel spectrogram │   │  ElevenLabs TTS  │   │  ChromaDB store  │
   │  AR overlay render  │   │  Signature match │   │  (British butler)│   │  Spec retrieval  │
   └──────────┬──────────┘   └────────┬─────────┘   └────────┬─────────┘   └────────┬─────────┘
              │                       │                      │                      │
              └───────────────┬───────┴──────────┬───────────┘                      │
                              ▼                  ▼                                  │
                    ┌────────────────────────────────────┐                          │
                    │        J.A.R.V.I.S.  PERSONA       │◄─────────────────────────┘
                    │  Claude (claude-opus-4-8) streaming │
                    │  · persona system prompt (cached)   │
                    │  · multi-day project memory         │
                    │  · structured findings injection    │
                    └──────────────────┬─────────────────┘
                                       ▼
                    ┌────────────────────────────────────┐
                    │       HUD  (FastAPI + WebSocket)   │
                    │  Golden holographic ring interface │
                    │  video feed · spectrogram · chat   │
                    └────────────────────────────────────┘
```

### Design principles

| Principle | Implementation |
|---|---|
| **Real-time first** | Every pipeline is an independent `asyncio` task; frames and audio chunks flow through bounded queues so a slow consumer never stalls a producer. |
| **Graceful degradation** | Every heavy dependency (YOLO, Whisper, ElevenLabs, sounddevice) is optional. Missing hardware or keys ⇒ the module runs in simulation mode and the rest of the system carries on. |
| **Persona isolation** | All "personality" lives in one system prompt in `persona/jarvis.py`. The pipelines emit neutral structured events; J.A.R.V.I.S. narrates them. |
| **Multi-day memory** | Conversation + project state persist to disk (`~/.moto_jarvis/garage/`), so Tuesday's carburetor teardown is remembered on Saturday. |
| **Prompt-cache aware** | The large persona prompt is marked `cache_control: ephemeral`, so every streamed turn after the first reads the prefix from cache. |

---

## 2. Tech Stack

| Layer | Technology | Why |
|---|---|---|
| Vision | **OpenCV**, **Ultralytics YOLOv8** | Live capture, component detection (carburetor, caliper, stator…), fault heuristics (leaks, chain slack, tire wear, rust), AR overlay rendering. |
| Audio | **sounddevice**, **Librosa**, **NumPy/SciPy** | Live PCM capture, mel-spectrogram analysis, RPM estimation, acoustic-signature comparison against a healthy-engine database. |
| Wake/VAD | **webrtcvad** | Hands-free: detect speech onset before spinning up Whisper. |
| STT | **OpenAI Whisper** (local) | Robust speech-to-text over garage noise. |
| LLM | **Claude — `claude-opus-4-8`** via the official `anthropic` Python SDK | Streaming responses, adaptive thinking, prompt caching. |
| TTS | **ElevenLabs** | Low-latency streamed synthesis with a refined British voice. |
| RAG | **ChromaDB** + embeddings | Torque specs, wiring diagrams, maintenance schedules keyed to the visually identified make/model. |
| HUD | **FastAPI + WebSocket**, single-file canvas HUD | The golden holographic ring interface (see `web/index.html`). |

---

## 3. Repository Layout

```
moto_jarvis/
├── config.py               # All tunables & API keys in one place
├── main.py                 # Entry point — boots the orchestrator
├── core/
│   └── orchestrator.py     # The asyncio heart: wires every pipeline together
├── vision/
│   ├── component_detector.py   # YOLOv8 component detection
│   ├── fault_detector.py       # Leak / rust / tire / chain heuristics (OpenCV)
│   └── ar_overlay.py           # AR guidance rendering
├── audio/
│   ├── engine_listener.py      # Microphone capture ring buffer
│   ├── acoustic_diagnostics.py # Librosa spectrogram analysis + diagnosis
│   └── signature_db.py         # Healthy-engine acoustic fingerprints
├── persona/
│   ├── jarvis.py               # Claude streaming + the J.A.R.V.I.S. persona
│   └── memory.py               # Multi-day project memory (disk-persisted)
├── speech/
│   ├── vad.py                  # Voice-activity detection
│   ├── stt.py                  # Whisper transcription
│   └── tts.py                  # ElevenLabs British-butler synthesis
├── rag/
│   └── knowledge_base.py       # Manual ingestion + retrieval
├── server.py               # FastAPI + WebSocket bridge to the HUD
web/
└── index.html              # The golden holographic HUD
data/
└── specs/                  # Sample OEM spec sheets (JSON)
```

---

## 4. Quick Start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # heavy extras are optional — see below

cp .env.example .env                     # add ANTHROPIC_API_KEY (+ ELEVENLABS_API_KEY)

python -m moto_jarvis.main               # boots orchestrator + HUD on :8720
# open http://localhost:8720  →  the golden ring interface
```

**Minimal install** (no camera/mic/GPU — text-only chat with full persona + RAG):

```bash
pip install anthropic fastapi uvicorn numpy websockets python-dotenv
```

Everything else (`ultralytics`, `opencv-python`, `librosa`, `sounddevice`,
`openai-whisper`, `webrtcvad`, `chromadb`, `elevenlabs`) unlocks the
corresponding pipeline when installed. The system detects what's available at
boot and reports it — politely, of course.

---

## 5. How a Diagnosis Flows

1. **You speak**: *"Jarvis, the bike sounds rough at idle."* → VAD gates the mic → Whisper transcribes.
2. **Audio pipeline** grabs the last 5 s of engine audio → Librosa builds a mel spectrogram → compares against the healthy-idle fingerprint → emits `{"finding": "irregular_idle", "rpm": 1240, "variance": "high", "suspect": "carburetor_sync"}`.
3. **Vision pipeline** confirms the camera sees `carburetor (0.91)` on a `honda_cbr600rr` → RAG retrieves the carb-sync procedure + torque specs for that model.
4. **J.A.R.V.I.S.** receives your words *plus* the structured findings *plus* the retrieved manual excerpts, and streams back: *"Sir, the idle is fluctuating ±180 RPM — textbook carburettor desynchronisation. If you'd direct your attention to the highlighted screws on screen… and do try not to lose the washers this time."*
5. **AR overlay** draws golden target rings on the sync screws; **ElevenLabs** speaks the response while the text streams to the HUD.

---

## 6. Phone Mode — your phone as J.A.R.V.I.S.'s eyes and ears

The HUD can capture the **phone's** camera and microphone and stream them to
the server, so you hold the phone up to the bike and the vision/audio
pipelines analyse *that* feed (annotated AR frames stream straight back to
the phone's screen).

Browsers only grant camera/mic access to **secure origins**, so phone mode
needs HTTPS:

```bash
pip install cryptography
python scripts/make_cert.py        # writes certs/ + prints the .env lines
# add the printed SSL_CERTFILE / SSL_KEYFILE lines to .env, restart the server
```

Then, on the phone (same Wi-Fi as the computer):

1. Browse to `https://<computer-LAN-IP>:8720` — accept the one-time
   self-signed-certificate warning (*Advanced → Proceed*).
2. Tap **⧉ LINK SENSORS** and grant camera + microphone access.
3. Point the rear camera at the bike — detections and AR reticles appear on
   the live feed; engine audio is diagnosed continuously.
4. **Hold 🎙 HOLD TO TALK**, speak, release — Whisper transcribes and
   J.A.R.V.I.S. replies.

> Prefer a warning-free setup? Put the computer and phone on
> [Tailscale](https://tailscale.com) and use `tailscale cert` for real HTTPS.

---

*Iron Man not included. Batteries, sarcasm, and torque specs sold separately.*
