"""Acoustic diagnostics — turning engine noise into mechanical findings.

Pipeline per analysis pass (default: last 5 s of audio):

1. **Mel spectrogram** (librosa) → the raw acoustic picture.
2. **Feature extraction** — band-energy profile, spectral centroid,
   percussive onset rate, and RPM estimate (autocorrelation of the
   low-frequency envelope: firing events are beautifully periodic).
3. **Signature comparison** — per-feature ratios against the healthy
   fingerprint for the identified bike (signature_db).
4. **Rule evaluation** — deviations map to named faults with confidences.

Output is a structured dict the persona can narrate:

    {"rpm": 1240, "rpm_variance": 180, "findings": [
        {"fault": "valve_tapping", "confidence": 0.83, "explanation": ...}
    ], "spectrogram": [[...8 bands x 60 frames...]]}
"""

from __future__ import annotations

import logging

import numpy as np

from ..config import CONFIG
from .signature_db import FAULT_RULES, get_signature, pool_bands

try:
    import librosa

    _HAS_LIBROSA = True
except ImportError:
    _HAS_LIBROSA = False

log = logging.getLogger("jarvis.audio.diagnostics")


class AcousticDiagnostics:
    """Stateless analyser: feed it audio snapshots, receive diagnoses."""

    def __init__(self) -> None:
        self._sr = CONFIG.audio.sample_rate
        if not _HAS_LIBROSA:
            log.warning(
                "librosa unavailable — acoustic diagnostics will use "
                "numpy-only approximations. Less finesse, same enthusiasm."
            )

    # ------------------------------------------------------------------ main
    def diagnose(self, audio: np.ndarray, bike_identity: str | None = None) -> dict:
        """Analyse a snapshot of engine audio and return structured findings."""
        if audio is None or len(audio) < self._sr:  # need at least 1 s
            return {"status": "insufficient_audio", "findings": []}

        features = self._extract_features(audio)
        signature = get_signature(bike_identity)

        # ── Compare against the healthy fingerprint ────────────────────
        ratios = {
            "onset_rate": features["onset_rate"] / max(signature.onset_rate, 1e-6),
            "centroid_hz": features["centroid_hz"] / max(signature.centroid_hz, 1e-6),
            # RPM variance ratio vs. an allowed ±5% wander of mid-idle
            "rpm_variance": features["rpm_variance"]
            / max(0.05 * np.mean(signature.idle_rpm), 1e-6),
        }

        findings: list[dict] = []
        for feature, direction, threshold, fault, explanation in FAULT_RULES:
            r = ratios.get(feature)
            if r is None:
                continue
            triggered = r > threshold if direction == "above" else r < threshold
            if triggered:
                # Confidence grows with how far past the threshold we are
                excess = (r / threshold) if direction == "above" else (threshold / max(r, 1e-6))
                findings.append({
                    "fault": fault,
                    "confidence": round(float(min(0.98, 0.5 + 0.25 * (excess - 1) + 0.3)), 2),
                    "explanation": explanation,
                    "feature": feature,
                    "measured_ratio": round(float(r), 2),
                })

        # Out-of-window idle is its own finding
        lo, hi = signature.idle_rpm
        if features["rpm"] and not (lo <= features["rpm"] <= hi):
            findings.append({
                "fault": "idle_out_of_spec",
                "confidence": 0.7,
                "explanation": f"Idle at {features['rpm']:.0f} RPM vs. spec {lo:.0f}–{hi:.0f}.",
                "feature": "rpm",
                "measured_ratio": round(features["rpm"] / ((lo + hi) / 2), 2),
            })

        return {
            "status": "ok",
            "signature": signature.name,
            "rpm": round(features["rpm"], 0) if features["rpm"] else None,
            "rpm_variance": round(features["rpm_variance"], 0),
            "band_profile": [round(float(b), 4) for b in features["band_profile"]],
            "spectrogram_preview": features["spectrogram_preview"],
            "findings": findings,
        }

    # -------------------------------------------------------------- features
    def _extract_features(self, audio: np.ndarray) -> dict:
        if _HAS_LIBROSA:
            return self._extract_librosa(audio)
        return self._extract_numpy(audio)

    def _extract_librosa(self, audio: np.ndarray) -> dict:
        cfg = CONFIG.audio
        mel = librosa.feature.melspectrogram(
            y=audio, sr=self._sr, n_mels=cfg.n_mels, n_fft=cfg.n_fft
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)

        band_profile = pool_bands(mel.mean(axis=1))
        centroid = float(
            librosa.feature.spectral_centroid(y=audio, sr=self._sr).mean()
        )
        # Percussive onsets — valve ticks and knocks are transients
        onsets = librosa.onset.onset_detect(y=audio, sr=self._sr, units="time")
        duration = len(audio) / self._sr
        onset_rate = len(onsets) / max(duration, 1e-6)

        rpm, rpm_var = self._estimate_rpm(audio)

        # An 8-band × 60-frame thumbnail for the HUD spectrogram widget
        preview = self._spectrogram_preview(mel_db)

        return {
            "band_profile": band_profile,
            "centroid_hz": centroid,
            "onset_rate": onset_rate,
            "rpm": rpm,
            "rpm_variance": rpm_var,
            "spectrogram_preview": preview,
        }

    def _extract_numpy(self, audio: np.ndarray) -> dict:
        """FFT-only approximations when librosa is not installed."""
        spec = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
        freqs = np.fft.rfftfreq(len(audio), 1 / self._sr)
        power = spec ** 2
        centroid = float((freqs * power).sum() / max(power.sum(), 1e-9))

        # Crude onset rate: zero-crossings of the smoothed envelope derivative
        env = np.convolve(np.abs(audio), np.ones(256) / 256, mode="same")
        d = np.diff(env)
        onsets = np.count_nonzero((d[:-1] > 0) & (d[1:] <= 0) & (env[1:-1] > env.mean() * 1.5))
        onset_rate = onsets / (len(audio) / self._sr)

        rpm, rpm_var = self._estimate_rpm(audio)
        band_profile = pool_bands(
            np.array([power[(freqs >= f0) & (freqs < f1)].mean() + 1e-12
                      for f0, f1 in zip(np.linspace(0, 4000, 9)[:-1],
                                        np.linspace(0, 4000, 9)[1:])])
        )
        return {
            "band_profile": band_profile,
            "centroid_hz": centroid,
            "onset_rate": float(onset_rate),
            "rpm": rpm,
            "rpm_variance": rpm_var,
            "spectrogram_preview": [],
        }

    # ------------------------------------------------------------------- rpm
    def _estimate_rpm(self, audio: np.ndarray) -> tuple[float | None, float]:
        """Estimate engine RPM from the periodicity of the firing envelope.

        We autocorrelate the rectified low-passed envelope in 1-second hops;
        the dominant lag is the firing period. For a 4-stroke inline-four the
        firing frequency is  RPM/60 * (cylinders/2)  — we assume 4 cylinders
        here; the RAG layer refines this once the bike model is known.
        """
        hop = self._sr  # 1 s windows
        rpms: list[float] = []
        for start in range(0, len(audio) - hop, hop):
            win = np.abs(audio[start:start + hop])
            win = win - win.mean()
            ac = np.correlate(win, win, mode="full")[hop:]
            # Search lags corresponding to 500–3000 RPM firing rates
            f_lo, f_hi = 500 / 60 * 2, 3000 / 60 * 2  # firing Hz for 4 cyl
            lag_lo, lag_hi = int(self._sr / f_hi), int(self._sr / f_lo)
            if lag_hi >= len(ac):
                continue
            lag = lag_lo + int(np.argmax(ac[lag_lo:lag_hi]))
            firing_hz = self._sr / lag
            rpms.append(firing_hz / 2 * 60)
        if not rpms:
            return None, 0.0
        return float(np.median(rpms)), float(np.std(rpms))

    @staticmethod
    def _spectrogram_preview(mel_db: np.ndarray, bands: int = 16, frames: int = 60) -> list:
        """Downsample a mel spectrogram to a tiny grid for the HUD widget."""
        b = np.array_split(mel_db, bands, axis=0)
        rows = np.stack([c.mean(axis=0) for c in b])
        f = np.array_split(rows, frames, axis=1)
        grid = np.stack([c.mean(axis=1) for c in f], axis=1)
        # Normalise 0..1 for the HUD
        g = (grid - grid.min()) / max(grid.max() - grid.min(), 1e-9)
        return np.round(g, 3).tolist()
