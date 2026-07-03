"""Acoustic-signature database of healthy (and known-faulty) engines.

Each signature is a compact statistical fingerprint of a mel spectrogram:
per-band energy means + variances, spectral centroid, and percussive-onset
rate. Comparing a live capture against the healthy fingerprint for the
identified bike yields per-feature deviations, which map onto named faults.

In production these fingerprints are learned from a labelled corpus of
recordings ("healthy CBR600RR idle", "CBR600RR with cam-chain rattle", …).
The bundled entries are hand-tuned reference values so the demo pipeline is
fully functional end-to-end.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EngineSignature:
    """Statistical fingerprint of an engine state."""

    name: str
    # Expected idle RPM window
    idle_rpm: tuple[float, float]
    # Mel-band energy profile (normalised, length == n_mels bins pooled to 8)
    band_profile: tuple[float, ...]
    # Percussive onsets per second at healthy idle (ticks/knocks push this up)
    onset_rate: float
    # Spectral centroid in Hz (exhaust leaks push this up; misfires down)
    centroid_hz: float


# Fingerprints keyed by bike identity (matches vision's bike_identity strings)
HEALTHY_SIGNATURES: dict[str, EngineSignature] = {
    "honda_cbr600rr": EngineSignature(
        name="Honda CBR600RR — healthy idle",
        idle_rpm=(1150.0, 1450.0),
        band_profile=(0.32, 0.24, 0.16, 0.10, 0.07, 0.05, 0.035, 0.025),
        onset_rate=22.0,     # firing events/sec at ~1300 rpm, 4 cyl
        centroid_hz=850.0,
    ),
    "generic_4cyl": EngineSignature(
        name="Generic inline-four — healthy idle",
        idle_rpm=(1000.0, 1500.0),
        band_profile=(0.30, 0.25, 0.17, 0.11, 0.07, 0.05, 0.03, 0.02),
        onset_rate=20.0,
        centroid_hz=900.0,
    ),
}

# How feature deviations map to named mechanical suspects.
# (feature, direction, threshold, fault, explanation)
FAULT_RULES: list[tuple[str, str, float, str, str]] = [
    ("onset_rate", "above", 1.5, "valve_tapping",
     "Sharp percussive events far above the firing rate — classic valve-train tick."),
    ("onset_rate", "below", 0.6, "engine_misfire",
     "Missing firing events — one or more cylinders are taking unscheduled holidays."),
    ("centroid_hz", "above", 1.6, "exhaust_leak",
     "Excess high-frequency hiss shifting the spectral centroid upward — escaping exhaust gas."),
    ("rpm_variance", "above", 2.0, "irregular_idle",
     "Idle speed is wandering well beyond spec — suspect carburettor sync or an air leak."),
]


def get_signature(bike_identity: str | None) -> EngineSignature:
    """Return the best fingerprint for a bike, falling back to generic."""
    if bike_identity and bike_identity in HEALTHY_SIGNATURES:
        return HEALTHY_SIGNATURES[bike_identity]
    return HEALTHY_SIGNATURES["generic_4cyl"]


def pool_bands(mel_energy: np.ndarray, n_pools: int = 8) -> np.ndarray:
    """Pool an n_mels-length energy vector down to a comparable 8-band profile."""
    chunks = np.array_split(mel_energy, n_pools)
    pooled = np.array([c.mean() for c in chunks], dtype=np.float64)
    total = pooled.sum()
    return pooled / total if total > 0 else pooled
