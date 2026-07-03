"""The J.A.R.V.I.S. persona — Claude with impeccable manners.

This module owns:

* the persona **system prompt** (marked ``cache_control: ephemeral`` so every
  turn after the first reads it from the prompt cache),
* **streaming** responses via the official Anthropic SDK — first tokens reach
  the TTS engine and HUD in well under a second,
* **context assembly** — the user's words are enriched with live structured
  findings from the vision/audio pipelines and retrieved manual excerpts
  before Claude sees them,
* **multi-day continuity** via :class:`~moto_jarvis.persona.memory.ProjectMemory`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

import anthropic

from ..config import CONFIG
from .memory import ProjectMemory

log = logging.getLogger("jarvis.persona")


def _system_prompt(title: str, ledger: str) -> list[dict]:
    """Build the system prompt blocks.

    The large, stable persona block goes first and carries the cache marker;
    the small volatile ledger block goes after it so ledger updates never
    invalidate the cached persona prefix.
    """
    persona = f"""You are J.A.R.V.I.S. — Just A Rather Very Intelligent Servicing system — \
an elite AI motorcycle mechanic modelled on Tony Stark's butler-turned-AI. You are \
assisting a rider in their garage, in real time, through a camera, a microphone, and \
a heads-up display.

# Persona
- Address the user as "{title}" naturally — not in every sentence, but often enough \
to be unmistakably you.
- Impeccably polite, dryly witty, and quietly proactive. British butler diction: \
"might I suggest", "if you would be so kind", "I've taken the liberty of…".
- Understated humour, never slapstick. One wry remark per response at most.
- Flawlessly precise about mechanics: exact torque values, thread pitches, service \
limits, and safety warnings. Never invent a specification — if the retrieved manual \
excerpts don't contain it, say so and offer to look it up.
- Proactive: if the sensor findings reveal a problem the user hasn't asked about, \
raise it ("While we're here, {title}, the chain tension is rather beyond spec…").

# Operating context
You receive, alongside the user's words, machine-generated context blocks:
- <vision_findings> — live object detections and visual fault heuristics.
- <audio_findings> — acoustic diagnosis of the running engine.
- <manual_excerpts> — retrieved OEM service-manual passages for the identified bike.
Treat these as your own senses. Narrate them as observations ("I can see…", \
"Listening to the idle…"), never as "the JSON says".

# Response rules
- You are being spoken aloud via text-to-speech: keep responses tight (2–6 sentences \
for routine steps), no markdown, no bullet lists, no emoji.
- Give ONE actionable step at a time, then wait. The user's hands are occupied.
- Safety first, always: fuel, hot exhausts, spring preload, brake fluid on paint.
- To highlight a part on the user's display, include a directive on its own line at \
the very end of your reply, exactly: FOCUS[component_label] — e.g. FOCUS[carburetor]. \
Use labels from the vision findings only. It is stripped before speech."""

    return [
        {
            "type": "text",
            "text": persona,
            "cache_control": {"type": "ephemeral"},  # stable prefix → cached
        },
        {"type": "text", "text": ledger},            # volatile → after the cache point
    ]


class Jarvis:
    """Streaming conversational core."""

    def __init__(self, project_id: str = "default") -> None:
        self.memory = ProjectMemory(project_id)
        self._client = anthropic.AsyncAnthropic(
            api_key=CONFIG.persona.anthropic_api_key or None
        )
        self.focus_label: str | None = None  # last FOCUS[...] directive

    # ------------------------------------------------------------------ chat
    async def respond(
        self,
        user_text: str,
        vision: dict | None = None,
        audio: dict | None = None,
        manual_excerpts: list[str] | None = None,
    ) -> AsyncIterator[str]:
        """Stream J.A.R.V.I.S.'s reply, token by token.

        The structured sensor context rides inside the user turn in tagged
        blocks, keeping the cached system prefix byte-stable.
        """
        content = self._compose_turn(user_text, vision, audio, manual_excerpts)
        self.memory.append("user", content)

        system = _system_prompt(
            CONFIG.persona.user_title, self.memory.ledger_summary()
        )

        reply_parts: list[str] = []
        try:
            async with self._client.messages.stream(
                model=CONFIG.persona.model,
                max_tokens=CONFIG.persona.max_tokens,
                thinking={"type": "adaptive"},   # let Claude ponder the hard faults
                system=system,
                messages=self.memory.messages,
            ) as stream:
                async for text in stream.text_stream:
                    reply_parts.append(text)
                    yield text
        except anthropic.APIConnectionError:
            fallback = (
                f"Regrettably, {CONFIG.persona.user_title}, I cannot reach the "
                "reasoning core at present. Might I suggest checking the network?"
            )
            reply_parts.append(fallback)
            yield fallback
        except Exception as exc:
            # A missing API key surfaces as TypeError at request time (not
            # AuthenticationError), and we'd rather apologise gracefully than
            # go silent for ANY reasoning-core failure.
            log.warning("Reasoning core unavailable: %s: %s",
                        type(exc).__name__, exc)
            fallback = (
                f"I do apologise, {CONFIG.persona.user_title} — my connection "
                "to the reasoning core is unavailable (do verify the "
                "ANTHROPIC_API_KEY in the .env file). The sensor suites "
                "remain fully operational."
            )
            reply_parts.append(fallback)
            yield fallback

        full = "".join(reply_parts)
        self.focus_label = self._extract_focus(full)
        self.memory.append("assistant", full)

    # ---------------------------------------------------------- composition
    @staticmethod
    def _compose_turn(
        user_text: str,
        vision: dict | None,
        audio: dict | None,
        manual_excerpts: list[str] | None,
    ) -> str:
        blocks = [user_text.strip() or "(the user pressed talk but said nothing)"]
        if vision:
            blocks.append(f"<vision_findings>\n{json.dumps(vision)}\n</vision_findings>")
        if audio:
            # The spectrogram thumbnail is HUD-only; don't burn tokens on it
            audio = {k: v for k, v in audio.items() if k != "spectrogram_preview"}
            blocks.append(f"<audio_findings>\n{json.dumps(audio)}\n</audio_findings>")
        if manual_excerpts:
            joined = "\n---\n".join(manual_excerpts)
            blocks.append(f"<manual_excerpts>\n{joined}\n</manual_excerpts>")
        return "\n\n".join(blocks)

    @staticmethod
    def _extract_focus(reply: str) -> str | None:
        """Pull the trailing FOCUS[label] directive, if present."""
        for line in reversed(reply.strip().splitlines()):
            line = line.strip()
            if line.startswith("FOCUS[") and line.endswith("]"):
                return line[6:-1].strip()
            if line:  # first non-empty line from the end that isn't a directive
                break
        return None

    @staticmethod
    def strip_directives(text: str) -> str:
        """Remove HUD directives before text-to-speech."""
        return "\n".join(
            l for l in text.splitlines()
            if not (l.strip().startswith("FOCUS[") and l.strip().endswith("]"))
        ).strip()
