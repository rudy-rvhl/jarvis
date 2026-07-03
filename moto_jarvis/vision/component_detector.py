"""Real-time motorcycle component detection.

YOLOv8 provides the object detector; this module wraps it with:

* lazy model loading (a cold GPU should never block boot),
* a motorcycle-parts label vocabulary,
* graceful simulation mode when `ultralytics`/`opencv` are absent, so the
  rest of the system — and its personality — keep functioning.

"One does one's best with the optics one is given, Sir."
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from ..config import CONFIG

log = logging.getLogger("jarvis.vision")

# In production you would fine-tune YOLOv8 on an annotated motorcycle-parts
# dataset and this list becomes the model's own class names. The stock COCO
# checkpoint knows "motorcycle" but not "carburetor", so we keep the target
# vocabulary here as the single source of truth for the whole system.
MOTO_COMPONENTS = [
    "carburetor",
    "brake_caliper",
    "brake_disc",
    "stator",
    "chain",
    "sprocket",
    "front_tire",
    "rear_tire",
    "exhaust_header",
    "muffler",
    "radiator",
    "oil_filter",
    "spark_plug",
    "fork_seal",
    "shock_absorber",
    "battery",
    "fuel_tank",
    "air_filter",
]


@dataclass
class Detection:
    """One detected component in a frame."""

    label: str
    confidence: float
    # Bounding box in pixel coords: (x1, y1, x2, y2)
    box: tuple[int, int, int, int]

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "box": list(self.box),
        }


@dataclass
class FrameAnalysis:
    """Everything the vision pipeline concluded about a single frame."""

    timestamp: float
    detections: list[Detection] = field(default_factory=list)
    bike_identity: str | None = None  # e.g. "honda_cbr600rr" once recognised

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "detections": [d.to_dict() for d in self.detections],
            "bike_identity": self.bike_identity,
        }


class ComponentDetector:
    """YOLOv8-backed detector with a simulation fallback.

    Usage::

        detector = ComponentDetector()
        analysis = detector.analyze(frame_bgr)   # numpy HxWx3 uint8
    """

    def __init__(self) -> None:
        self._model = None
        self._simulated = False
        self._load_model()

    # ------------------------------------------------------------------ setup
    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO  # heavy import — done once, here

            self._model = YOLO(CONFIG.vision.yolo_model)
            log.info("YOLOv8 online. Visual acuity: excellent.")
        except Exception as exc:  # ImportError, missing weights, no GPU…
            self._simulated = True
            log.warning(
                "YOLOv8 unavailable (%s). Vision running in simulation mode — "
                "I shall pretend to see things with great confidence.", exc
            )

    # --------------------------------------------------------------- analysis
    def analyze(self, frame: np.ndarray) -> FrameAnalysis:
        """Run detection on one BGR frame and return structured findings."""
        if self._simulated or self._model is None:
            return self._simulate(frame)

        results = self._model(
            frame,
            conf=CONFIG.vision.confidence_threshold,
            verbose=False,
        )[0]

        detections: list[Detection] = []
        names = results.names  # class-id -> label mapping from the checkpoint
        for box in results.boxes:
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            detections.append(
                Detection(
                    label=names[int(box.cls[0])],
                    confidence=float(box.conf[0]),
                    box=(x1, y1, x2, y2),
                )
            )

        return FrameAnalysis(
            timestamp=time.time(),
            detections=detections,
            bike_identity=self._identify_bike(detections),
        )

    def _identify_bike(self, detections: list[Detection]) -> str | None:
        """Make/model recognition hook.

        A production build runs a second classifier head (or an embedding
        match against a gallery of known bikes) once a full-bike detection is
        stable for a few frames. The identity string is the key the RAG
        pipeline uses to select the correct service manual.
        """
        if any(d.label == "motorcycle" and d.confidence > 0.8 for d in detections):
            return "honda_cbr600rr"  # placeholder identity for the demo dataset
        return None

    # ------------------------------------------------------------- simulation
    def _simulate(self, frame: np.ndarray) -> FrameAnalysis:
        """Deterministic pretend-detections so the HUD and persona still work."""
        h, w = frame.shape[:2] if frame is not None else (720, 1280)
        # A slow orbit so the HUD overlay visibly tracks "something".
        t = time.time()
        cx = int(w / 2 + (w / 4) * np.cos(t / 3))
        cy = int(h / 2 + (h / 5) * np.sin(t / 3))
        return FrameAnalysis(
            timestamp=t,
            detections=[
                Detection("carburetor", 0.91, (cx - 90, cy - 60, cx + 90, cy + 60)),
                Detection("chain", 0.78, (int(w * 0.6), int(h * 0.7), int(w * 0.95), int(h * 0.85))),
            ],
            bike_identity="honda_cbr600rr",
        )
