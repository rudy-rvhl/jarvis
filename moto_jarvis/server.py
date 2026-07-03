"""FastAPI + WebSocket bridge between the orchestrator and the golden HUD.

* ``GET  /``          → serves ``web/index.html`` (the holographic interface)
* ``WS   /ws``        → bi-directional: HUD receives vision/audio/chat events,
                        and sends user text (``{"type": "say", "text": ...}``).

The HUD is a single self-contained file — no build step, no CDN. Exactly the
sort of tidy engineering J.A.R.V.I.S. approves of.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from .config import CONFIG
from .core.orchestrator import Orchestrator

log = logging.getLogger("jarvis.server")

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(title="Moto-J.A.R.V.I.S.")

_clients: set[WebSocket] = set()
_orchestrator: Orchestrator | None = None


async def broadcast(message: dict) -> None:
    """Push an event to every connected HUD, dropping dead sockets quietly."""
    if not _clients:
        return
    payload = json.dumps(message)
    dead: list[WebSocket] = []
    for ws in _clients:
        try:
            await ws.send_text(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        _clients.discard(ws)


@app.on_event("startup")
async def _startup() -> None:
    global _orchestrator
    _orchestrator = Orchestrator(broadcast)
    await _orchestrator.start()


@app.get("/")
async def index() -> HTMLResponse:
    return HTMLResponse((WEB_DIR / "index.html").read_text())


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    _clients.add(ws)
    log.info("HUD connected (%d client(s) online).", len(_clients))
    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            if _orchestrator is None:
                continue
            kind = msg.get("type")
            if kind == "say":
                # Fire-and-forget so the socket keeps receiving broadcasts
                asyncio.create_task(
                    _orchestrator.handle_utterance(str(msg.get("text", "")))
                )
            elif kind == "frame":
                # Phone camera frame (base64 JPEG) — becomes the active eyes
                _orchestrator.ingest_remote_frame(msg.get("jpeg", ""))
            elif kind == "engine_audio":
                # Continuous phone-mic PCM — becomes the active ears
                _orchestrator.ingest_remote_audio(
                    msg.get("pcm", ""), int(msg.get("sr", 16_000))
                )
            elif kind == "utterance":
                # A complete hold-to-talk voice clip → Whisper → J.A.R.V.I.S.
                import base64 as _b64

                pcm = _b64.b64decode(msg.get("pcm", ""))
                asyncio.create_task(
                    _orchestrator.handle_voice_pcm(pcm, int(msg.get("sr", 16_000)))
                )
    except WebSocketDisconnect:
        pass
    finally:
        _clients.discard(ws)
        log.info("HUD disconnected (%d client(s) remain).", len(_clients))
