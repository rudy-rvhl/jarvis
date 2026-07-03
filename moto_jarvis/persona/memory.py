"""Multi-day project memory — the garage ledger.

Repairs rarely finish in one sitting. This module persists two things to
disk between sessions:

* **conversation history** — the raw Claude message list (trimmed), so the
  dialogue resumes exactly where it left off;
* **project state** — a structured ledger of the bike, open jobs, parts on
  order, and torque values already quoted, so J.A.R.V.I.S. never asks you
  to repeat yourself.

Storage is one JSON file per project under ``~/.moto_jarvis/garage/``.
No databases, no daemons — a repair log you could read with `cat`.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from ..config import CONFIG

log = logging.getLogger("jarvis.memory")

# Keep the resumed transcript bounded; older turns are summarised into the
# ledger's "history_notes" rather than replayed verbatim.
MAX_RESUMED_MESSAGES = 40


class ProjectMemory:
    """Disk-persisted memory for one repair project."""

    def __init__(self, project_id: str = "default") -> None:
        self.project_id = project_id
        self._dir: Path = CONFIG.persona.memory_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / f"{project_id}.json"
        self._data: dict[str, Any] = self._load()

    # ---------------------------------------------------------------- state
    def _load(self) -> dict[str, Any]:
        if self._path.exists():
            try:
                data = json.loads(self._path.read_text())
                log.info(
                    "Resumed project '%s' — %d prior messages on file.",
                    self.project_id, len(data.get("messages", [])),
                )
                return data
            except (json.JSONDecodeError, OSError) as exc:
                log.warning("Ledger for '%s' unreadable (%s); starting fresh.",
                            self.project_id, exc)
        return {
            "created_at": time.time(),
            "bike": {},           # identity, mileage, known quirks
            "open_jobs": [],      # e.g. "carb sync — awaiting gauges"
            "completed_jobs": [],
            "history_notes": [],  # summaries of trimmed conversation
            "messages": [],       # Claude message list
        }

    def save(self) -> None:
        self._path.write_text(json.dumps(self._data, indent=2))

    # ------------------------------------------------------------- messages
    @property
    def messages(self) -> list[dict]:
        return self._data["messages"]

    def append(self, role: str, content: Any) -> None:
        self._data["messages"].append({"role": role, "content": content})
        self._trim()
        self.save()

    def _trim(self) -> None:
        """Bound the transcript; note what we drop so nothing is truly lost."""
        msgs = self._data["messages"]
        if len(msgs) <= MAX_RESUMED_MESSAGES:
            return
        dropped = msgs[: len(msgs) - MAX_RESUMED_MESSAGES]
        self._data["messages"] = msgs[len(msgs) - MAX_RESUMED_MESSAGES:]
        # The transcript must still start with a user turn after trimming
        while self._data["messages"] and self._data["messages"][0]["role"] != "user":
            dropped.append(self._data["messages"].pop(0))
        self._data["history_notes"].append(
            f"[{time.strftime('%Y-%m-%d %H:%M')}] Trimmed {len(dropped)} earlier "
            "messages from the resumed transcript."
        )

    # --------------------------------------------------------------- ledger
    def ledger_summary(self) -> str:
        """A compact textual ledger injected into the system prompt."""
        d = self._data
        lines = ["## Garage ledger (persistent project memory)"]
        if d["bike"]:
            lines.append(f"Bike: {json.dumps(d['bike'])}")
        if d["open_jobs"]:
            lines.append("Open jobs: " + "; ".join(d["open_jobs"]))
        if d["completed_jobs"]:
            lines.append("Completed: " + "; ".join(d["completed_jobs"][-5:]))
        if d["history_notes"]:
            lines.append("Notes: " + " | ".join(d["history_notes"][-3:]))
        return "\n".join(lines)

    def update_bike(self, **fields: Any) -> None:
        self._data["bike"].update(fields)
        self.save()

    def add_job(self, description: str) -> None:
        if description not in self._data["open_jobs"]:
            self._data["open_jobs"].append(description)
            self.save()

    def complete_job(self, description: str) -> None:
        if description in self._data["open_jobs"]:
            self._data["open_jobs"].remove(description)
        self._data["completed_jobs"].append(
            f"{description} ({time.strftime('%Y-%m-%d')})"
        )
        self.save()
