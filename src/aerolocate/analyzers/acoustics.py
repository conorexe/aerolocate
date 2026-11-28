"""Room acoustics (Tier 3, research-grade) — indoors or out, and roughly how big.

This is labelled research-grade and means it. Reverberation time says nothing about *where*
a recording was made; what it says is whether the microphone was in an enclosed space and
roughly how large that space was. That is still useful, because it **contradicts** a whole
class of hypotheses: a recording with a 1.5 s reverberation tail was not made in an open
field, which matters when a Doppler candidate lands in one.

Method: Schroeder's backward integration of the decay after an impulsive event, fitted over
the −5 dB to −25 dB span and extrapolated to −60 dB (the standard T20 estimate, used because
real recordings rarely have 60 dB of clean decay above their noise floor). Estimates are
taken per octave band and reported with their spread, since a single number hides the fact
that a bass-heavy decay and a bright one mean different rooms.

The honest caveat: this needs an impulsive event with a clean decay — a door, a clap, a
footstep. Continuous outdoor recordings usually have none, in which case the module says so
rather than fitting the noise floor and reporting a number.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.signal as ss

from ..context import RunContext
from ..evidence import Evidence, EvidenceKind
from ..media import MediaBundle
from .base import Hints, register, skipped

#: Octave band centres for the per-band estimate, Hz. Capped by the 4 kHz working rate.
BANDS = (125.0, 250.0, 500.0, 1000.0)
#: Decay range the line is fitted over, dB below the peak. T20 rather than T30/T60 because
#: real recordings rarely offer 60 dB of clean decay.
FIT_FROM_DB = -5.0
FIT_TO_DB = -25.0
#: Minimum dynamic range above the noise floor for a usable fit.
MIN_RANGE_DB = 28.0
#: Below this RT60 a space reads as outdoors or heavily damped; above it, as a hall.
OUTDOOR_RT60_S = 0.25
LARGE_ROOM_RT60_S = 0.9


@dataclass
class RT60Estimate:
    rt60_s: float
    per_band: dict[float, float] = field(default_factory=dict)
    events_used: int = 0
    r2: float = float("nan")
    notes: list[str] = field(default_factory=list)

    @property
    def classification(self) -> str:
        if not np.isfinite(self.rt60_s):
            return "unknown"
        if self.rt60_s < OUTDOOR_RT60_S:
            return "outdoors or a small damped space"
        if self.rt60_s < LARGE_ROOM_RT60_S:
            return "an ordinary room"
        return "a large hard-surfaced space"

    def to_dict(self) -> dict:
        return {
            "rt60_s": None if not np.isfinite(self.rt60_s) else round(self.rt60_s, 3),
            "per_band_s": {str(int(k)): round(v, 3) for k, v in self.per_band.items()},
            "events_used": self.events_used,
            "fit_r2": None if not np.isfinite(self.r2) else round(self.r2, 3),
            "classification": self.classification,
            "notes": self.notes,
        }


def find_impulses(x: np.ndarray, sr: float, max_events: int = 8) -> list[int]:
    """Sample indices of impulsive events with a clean decay afterwards.

    Wants a sharp attack followed by *quiet* — an onset in the middle of continuous noise has
    no decay to measure, and fitting one anyway is how this technique produces nonsense.
    """
    env = np.abs(ss.hilbert(x)) if len(x) < 4_000_000 else np.abs(x)
    k = max(int(0.005 * sr), 1)
    env = np.convolve(env, np.ones(k) / k, "same")
    floor = np.median(env) or 1e-9
    peaks, _ = ss.find_peaks(env, height=floor * 20.0, distance=int(sr * 1.5))
    out: list[int] = []
    for p in peaks:
        tail = env[p:p + int(sr * 1.5)]
        if len(tail) < sr * 0.5:
            continue
        rng = 20 * np.log10(max(tail[0], 1e-12) / max(np.median(tail[-int(sr * 0.2):]), 1e-12))
        if rng < MIN_RANGE_DB:
            continue
        out.append(int(p))
        if len(out) >= max_events:
            break
    return out


def schroeder_rt60(x: np.ndarray, sr: float, start: int, band: tuple[float, float]
                   ) -> tuple[float, float]:
    """``(rt60, r2)`` from one impulse in one band, by backward integration."""
    nyq = sr / 2
    lo, hi = band[0] / nyq, min(band[1] / nyq, 0.98)
    if not (0 < lo < hi < 1):
        return float("nan"), float("nan")
    sos = ss.butter(4, [lo, hi], btype="band", output="sos")
    seg = ss.sosfiltfilt(sos, x[start:start + int(sr * 2.0)])
    if len(seg) < sr * 0.3:
        return float("nan"), float("nan")
    e = seg.astype(float) ** 2
    # Schroeder curve: energy remaining after each instant, in dB
    curve = np.cumsum(e[::-1])[::-1]
    curve = 10 * np.log10(np.maximum(curve / curve[0], 1e-12))
    t = np.arange(len(curve)) / sr
    sel = (curve <= FIT_FROM_DB) & (curve >= FIT_TO_DB)
    if sel.sum() < sr * 0.03:
        return float("nan"), float("nan")
    slope, icpt = np.polyfit(t[sel], curve[sel], 1)
    if slope >= -1e-6:
        return float("nan"), float("nan")
    pred = slope * t[sel] + icpt
    ss_res = float(np.sum((curve[sel] - pred) ** 2))
    ss_tot = float(np.sum((curve[sel] - curve[sel].mean()) ** 2)) or 1e-12
    return float(-60.0 / slope), float(1.0 - ss_res / ss_tot)


def estimate_rt60(x: np.ndarray, sr: float) -> RT60Estimate:
    events = find_impulses(x, sr)
    if not events:
        return RT60Estimate(
            float("nan"),
            notes=[
                "no impulsive event with a clean decay was found. Reverberation can only be "
                "measured from a transient that is followed by quiet; a continuous outdoor "
                "recording usually has none"
            ],
        )
    per_band: dict[float, list[float]] = {}
    r2s: list[float] = []
    for start in events:
        for centre in BANDS:
            if centre * 1.5 > sr / 2:
                continue
            rt, r2 = schroeder_rt60(x, sr, start, (centre / 1.414, centre * 1.414))
            if np.isfinite(rt) and 0.02 < rt < 12.0 and r2 > 0.8:
                per_band.setdefault(centre, []).append(rt)
                r2s.append(r2)
    if not per_band:
        return RT60Estimate(float("nan"), events_used=len(events),
                            notes=["impulses were found but none gave a clean energy decay"])
    med = {k: float(np.median(v)) for k, v in per_band.items()}
    return RT60Estimate(
        rt60_s=float(np.median(list(med.values()))),
        per_band=med,
        events_used=len(events),
        r2=float(np.median(r2s)) if r2s else float("nan"),
    )


class AcousticsAnalyzer:
    name = "acoustics"
    tier = 3
    pass_no = 1

    def applicable(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> str | None:
        if not bundle.has_audio:
            return "reverberation estimation needs an audio track"
        if bundle.info.likely_silent_track:
            return "the audio track appears to be silent"
        return None

    def run(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> list[Evidence]:
        reason = self.applicable(bundle, ctx, hints)
        if reason:
            return [skipped(self.name, reason, self.tier)]
        # a wider band than the Doppler path needs, since reverberation is measured up to 1 kHz
        x, sr = bundle.audio(sr=8000)
        if len(x) < sr * 5:
            return [skipped(self.name, "too little audio to measure a decay", self.tier)]
        est = estimate_rt60(x, sr)
        if not np.isfinite(est.rt60_s):
            return [
                Evidence(
                    analyzer=self.name,
                    kind=EvidenceKind.NEGATIVE,
                    summary="reverberation could not be measured: " + (est.notes[0] if est.notes else "no fit"),
                    confidence=0.0,
                    weight=0.0,
                    detail=est.to_dict(),
                )
            ]
        return [
            Evidence(
                analyzer=self.name,
                kind=EvidenceKind.NEGATIVE if est.rt60_s < OUTDOOR_RT60_S else EvidenceKind.CATEGORICAL,
                summary=(
                    f"RT60 ≈ {est.rt60_s:.2f} s from {est.events_used} impulsive event(s) — "
                    f"{est.classification}"
                ),
                confidence=float(np.clip(est.r2 if np.isfinite(est.r2) else 0.3, 0.0, 0.8)),
                # Tier 3, and it constrains the *kind* of place rather than the place. It is
                # recorded for the reader and given no weight in the spatial fusion.
                weight=0.0,
                detail={
                    **est.to_dict(),
                    "role": (
                        "reverberation says whether the microphone was enclosed and roughly "
                        "how large the space was. It is not location evidence and carries no "
                        "weight in the spatial fusion; it is reported so a reader can notice "
                        "when a candidate's setting contradicts the recording's acoustics."
                    ),
                },
            )
        ]


register(AcousticsAnalyzer())
