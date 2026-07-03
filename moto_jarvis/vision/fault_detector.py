"""Classical-CV fault heuristics.

YOLO tells us *what* is in frame; these OpenCV routines tell us *what's wrong
with it*. Each heuristic is intentionally simple and explainable — when
J.A.R.V.I.S. says "I detect a fluid leak beneath the engine casing, Sir",
we can point at exactly which pixels convinced it.

Heuristics implemented:

* ``detect_fluid_leak``   — dark glossy pooling regions below the engine line
* ``detect_rust``         — orange-brown hue clusters on metallic components
* ``estimate_chain_slack``— vertical deviation of the chain run between sprockets
* ``estimate_tire_wear``  — tread-groove contrast within a tire bounding box

Every function accepts a BGR frame (and, where relevant, a component bounding
box from the detector) and returns a finding dict or ``None``. Findings are
merged into the frame analysis by the orchestrator.
"""

from __future__ import annotations

import logging

import numpy as np

try:
    import cv2

    _HAS_CV2 = True
except ImportError:  # simulation mode — heuristics politely decline to run
    _HAS_CV2 = False

log = logging.getLogger("jarvis.vision.faults")

Box = tuple[int, int, int, int]


def _crop(frame: np.ndarray, box: Box) -> np.ndarray:
    x1, y1, x2, y2 = box
    h, w = frame.shape[:2]
    return frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]


def detect_fluid_leak(frame: np.ndarray) -> dict | None:
    """Look for dark, glossy pooling in the lower third of the frame.

    Oil and coolant on concrete read as low-value, low-saturation blobs with
    specular highlights. We threshold in HSV, keep only large connected
    components, and report the biggest one.
    """
    if not _HAS_CV2:
        return None

    h = frame.shape[0]
    floor = frame[int(h * 0.66):, :]  # leaks obey gravity, Sir
    hsv = cv2.cvtColor(floor, cv2.COLOR_BGR2HSV)

    # Dark + desaturated = suspected fluid film
    mask = cv2.inRange(hsv, (0, 0, 0), (180, 90, 70))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(biggest)
    if area < 1500:  # ignore shadows and small stains
        return None

    x, y, bw, bh = cv2.boundingRect(biggest)
    return {
        "fault": "fluid_leak",
        "severity": "high" if area > 8000 else "moderate",
        "region": [int(x), int(y + h * 0.66), int(x + bw), int(y + h * 0.66 + bh)],
        "note": "Dark glossy pooling detected below the engine line.",
    }


def detect_rust(frame: np.ndarray, box: Box) -> dict | None:
    """Orange-brown hue clustering inside a component's bounding box."""
    if not _HAS_CV2:
        return None

    crop = _crop(frame, box)
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # Rust lives around hue 5–25 with medium-high saturation
    mask = cv2.inRange(hsv, (5, 90, 60), (25, 255, 200))
    ratio = float(np.count_nonzero(mask)) / mask.size
    if ratio < 0.08:
        return None
    return {
        "fault": "rust",
        "severity": "high" if ratio > 0.25 else "moderate",
        "coverage": round(ratio, 3),
        "region": list(box),
        "note": f"Oxidation covers ~{ratio:.0%} of the component surface.",
    }


def estimate_chain_slack(frame: np.ndarray, chain_box: Box) -> dict | None:
    """Estimate chain slack from the sag of the lower chain run.

    We isolate strong horizontal-ish edges inside the chain's bounding box
    and measure the vertical spread of the lower run. Spec is typically
    25–35 mm of free play; we report in *relative* units and let the RAG
    layer convert using the known sprocket geometry for the identified bike.
    """
    if not _HAS_CV2:
        return None

    crop = _crop(frame, chain_box)
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)

    ys, _ = np.nonzero(edges)
    if len(ys) < 50:
        return None
    # Sag proxy: vertical spread of edge pixels relative to box height.
    spread = float(np.percentile(ys, 95) - np.percentile(ys, 5)) / max(crop.shape[0], 1)
    if spread < 0.55:  # taut chain — edges cluster in a narrow band
        return None
    return {
        "fault": "chain_slack",
        "severity": "moderate" if spread < 0.75 else "high",
        "sag_ratio": round(spread, 2),
        "region": list(chain_box),
        "note": "Lower chain run exhibits excessive vertical deviation.",
    }


def estimate_tire_wear(frame: np.ndarray, tire_box: Box) -> dict | None:
    """Tread-groove contrast: worn tires lose the dark groove pattern."""
    if not _HAS_CV2:
        return None

    crop = _crop(frame, tire_box)
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Healthy tread = strong periodic dark/light structure = high local stddev
    contrast = float(gray.std())
    if contrast > 38.0:
        return None  # plenty of groove definition remaining
    return {
        "fault": "tire_wear",
        "severity": "high" if contrast < 22.0 else "moderate",
        "tread_contrast": round(contrast, 1),
        "region": list(tire_box),
        "note": "Tread groove definition below service threshold.",
    }


def run_all(frame: np.ndarray, detections: list) -> list[dict]:
    """Run every applicable heuristic against a frame's detections."""
    findings: list[dict] = []

    leak = detect_fluid_leak(frame)
    if leak:
        findings.append(leak)

    for det in detections:
        box = tuple(det.box)
        if det.label in ("chain",):
            f = estimate_chain_slack(frame, box)
            if f:
                findings.append(f)
        if det.label in ("front_tire", "rear_tire"):
            f = estimate_tire_wear(frame, box)
            if f:
                findings.append(f)
        # Rust can afflict nearly anything metallic
        if det.label in ("exhaust_header", "chain", "brake_disc", "sprocket", "fork_seal"):
            f = detect_rust(frame, box)
            if f:
                findings.append(f)

    return findings
