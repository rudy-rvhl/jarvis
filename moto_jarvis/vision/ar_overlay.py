"""Augmented-reality overlay rendering.

Draws J.A.R.V.I.S.-style golden holographic guidance onto camera frames:

* target reticles + labels on detected components,
* pulsing "attention rings" on the part the user should touch next,
* fault callouts with severity colouring.

The palette deliberately matches the HUD (web/index.html): amber-gold on
near-black, like the Mark II boot sequence.
"""

from __future__ import annotations

import time

import numpy as np

try:
    import cv2

    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

# BGR palette — the golden JARVIS look
GOLD = (60, 161, 240)        # #F0A13C in BGR
GOLD_DIM = (40, 110, 170)
AMBER_WARN = (30, 120, 255)  # warnings run hotter
RED_ALERT = (60, 60, 230)


def _corner_reticle(frame: np.ndarray, box, color, thickness=2, frac=0.22) -> None:
    """Draw only the corners of a bounding box — the classic HUD reticle."""
    x1, y1, x2, y2 = box
    lx = int((x2 - x1) * frac)
    ly = int((y2 - y1) * frac)
    for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(frame, (px, py), (px + dx * lx, py), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (px, py), (px, py + dy * ly), color, thickness, cv2.LINE_AA)


def render(
    frame: np.ndarray,
    detections: list,
    faults: list[dict],
    focus_label: str | None = None,
) -> np.ndarray:
    """Return a copy of ``frame`` with the AR layer composited on top.

    ``focus_label`` — when J.A.R.V.I.S. says "turn *this* bolt", the persona
    sets the focus and that component gets the pulsing attention ring.
    """
    if not _HAS_CV2 or frame is None:
        return frame

    out = frame.copy()
    t = time.time()

    # ── Component reticles ──────────────────────────────────────────────
    for det in detections:
        box = det.box
        _corner_reticle(out, box, GOLD_DIM)
        label = f"{det.label.replace('_', ' ').upper()}  {det.confidence:.0%}"
        cv2.putText(out, label, (box[0], max(18, box[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, GOLD, 1, cv2.LINE_AA)

        # ── The pulsing "touch this one, Sir" ring ──────────────────────
        if focus_label and det.label == focus_label:
            cx = (box[0] + box[2]) // 2
            cy = (box[1] + box[3]) // 2
            base_r = max(box[2] - box[0], box[3] - box[1]) // 2 + 14
            pulse = int(6 * (1 + np.sin(t * 4)))  # 4 Hz breathing pulse
            cv2.circle(out, (cx, cy), base_r + pulse, GOLD, 2, cv2.LINE_AA)
            cv2.circle(out, (cx, cy), base_r + pulse + 10, GOLD_DIM, 1, cv2.LINE_AA)
            # Rotating tick marks around the ring, because style matters.
            for k in range(8):
                ang = t * 1.5 + k * np.pi / 4
                r0, r1 = base_r + pulse + 14, base_r + pulse + 22
                p0 = (int(cx + r0 * np.cos(ang)), int(cy + r0 * np.sin(ang)))
                p1 = (int(cx + r1 * np.cos(ang)), int(cy + r1 * np.sin(ang)))
                cv2.line(out, p0, p1, GOLD, 1, cv2.LINE_AA)

    # ── Fault callouts ──────────────────────────────────────────────────
    for fault in faults:
        color = RED_ALERT if fault.get("severity") == "high" else AMBER_WARN
        region = fault.get("region")
        if region:
            x1, y1, x2, y2 = (int(v) for v in region)
            _corner_reticle(out, (x1, y1, x2, y2), color, thickness=2)
            tag = f"! {fault['fault'].replace('_', ' ').upper()}"
            cv2.putText(out, tag, (x1, min(out.shape[0] - 6, y2 + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    return out
