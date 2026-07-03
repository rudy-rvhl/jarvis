"""Retrieval-Augmented Generation over service manuals & spec sheets.

Two retrieval tiers:

1. **Structured specs** (always available) — JSON spec sheets in
   ``data/specs/``, keyed by the vision pipeline's ``bike_identity``.
   Torque values, fluid capacities, service limits, maintenance schedules.
   Exact-match retrieval: when we know the bike and the topic, we hand
   Claude the literal numbers — no embedding fuzziness around torque specs,
   thank you very much.

2. **Semantic search** (optional, needs chromadb) — free-text manual pages
   (wiring diagram descriptions, procedure walkthroughs) are chunked and
   embedded; queries retrieve the top-k passages.

Both tiers return plain strings; the persona layer stitches them into
``<manual_excerpts>`` blocks.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from ..config import CONFIG

log = logging.getLogger("jarvis.rag")

# Keywords → spec-sheet sections. A query mentioning any keyword pulls that
# section verbatim into context.
SECTION_KEYWORDS: dict[str, list[str]] = {
    "torque_specs": ["torque", "tighten", "bolt", "nut", "nm", "ft-lb", "loose"],
    "fluids": ["oil", "coolant", "brake fluid", "capacity", "viscosity", "flush"],
    "chain": ["chain", "slack", "sprocket", "tension", "lube"],
    "valves": ["valve", "clearance", "shim", "tick", "tap", "cam"],
    "carburetor": ["carb", "carburetor", "carburettor", "idle", "sync", "jet", "mixture"],
    "electrical": ["stator", "battery", "charging", "wiring", "fuse", "regulator", "spark"],
    "brakes": ["brake", "caliper", "pad", "rotor", "disc", "lever", "bleed"],
    "tires": ["tire", "tyre", "pressure", "tread", "wear"],
    "maintenance_schedule": ["schedule", "interval", "service", "mileage", "maintenance"],
}


class KnowledgeBase:
    """Spec-sheet retrieval with optional semantic search on top."""

    def __init__(self) -> None:
        self._specs: dict[str, dict] = {}
        self._load_specs()
        self._collection = None
        self._init_chroma()

    # ------------------------------------------------------------- structured
    def _load_specs(self) -> None:
        specs_dir: Path = CONFIG.rag.specs_dir
        if not specs_dir.exists():
            log.warning("Spec directory %s missing — the library shelves are bare.",
                        specs_dir)
            return
        for path in specs_dir.glob("*.json"):
            try:
                self._specs[path.stem] = json.loads(path.read_text())
            except json.JSONDecodeError as exc:
                log.warning("Spec sheet %s is malformed: %s", path.name, exc)
        log.info("Loaded %d spec sheet(s): %s",
                 len(self._specs), ", ".join(self._specs) or "none")

    def lookup_specs(self, bike_identity: str | None, query: str) -> list[str]:
        """Pull relevant spec-sheet sections for the query."""
        if not bike_identity or bike_identity not in self._specs:
            return []
        sheet = self._specs[bike_identity]
        q = query.lower()

        hits: list[str] = []
        for section, keywords in SECTION_KEYWORDS.items():
            if section in sheet and any(k in q for k in keywords):
                hits.append(
                    f"[{sheet.get('display_name', bike_identity)} — {section}]\n"
                    + json.dumps(sheet[section], indent=1)
                )
        # Nothing keyword-matched but we know the bike? Give the overview.
        if not hits and "overview" in sheet:
            hits.append(
                f"[{sheet.get('display_name', bike_identity)} — overview]\n"
                + json.dumps(sheet["overview"], indent=1)
            )
        return hits

    # --------------------------------------------------------------- semantic
    def _init_chroma(self) -> None:
        try:
            import chromadb

            client = chromadb.PersistentClient(path=str(CONFIG.rag.chroma_dir))
            self._collection = client.get_or_create_collection("moto_manuals")
            log.info("Vector library online (%d passages).", self._collection.count())
        except Exception as exc:
            log.info("chromadb unavailable (%s) — semantic search disabled; "
                     "structured specs remain fully operational.", exc)

    def ingest_manual(self, bike_identity: str, text: str, chunk_chars: int = 900) -> int:
        """Chunk & embed a free-text manual. Returns number of chunks stored."""
        if self._collection is None:
            return 0
        chunks = [text[i:i + chunk_chars] for i in range(0, len(text), chunk_chars)]
        self._collection.add(
            documents=chunks,
            ids=[f"{bike_identity}-{i}" for i in range(len(chunks))],
            metadatas=[{"bike": bike_identity}] * len(chunks),
        )
        return len(chunks)

    def semantic_search(self, bike_identity: str | None, query: str) -> list[str]:
        if self._collection is None or self._collection.count() == 0:
            return []
        kwargs: dict = {"query_texts": [query], "n_results": CONFIG.rag.top_k}
        if bike_identity:
            kwargs["where"] = {"bike": bike_identity}
        res = self._collection.query(**kwargs)
        return res["documents"][0] if res["documents"] else []

    # ------------------------------------------------------------------- api
    def retrieve(self, bike_identity: str | None, query: str) -> list[str]:
        """The one call the orchestrator makes: structured first, semantic second."""
        excerpts = self.lookup_specs(bike_identity, query)
        excerpts += self.semantic_search(bike_identity, query)
        return excerpts[: CONFIG.rag.top_k + 2]  # keep the context tidy
