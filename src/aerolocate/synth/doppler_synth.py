"""Synthetic flyover audio with exactly known geometry.

Used to validate the detector and the curve fit without needing real recordings or ADS-B.
The renderer solves the **emission time** exactly rather than approximating it, because that
is the whole physical content of the method: a source emitting phase ``2*pi*f0*tau`` is heard
at ``t = tau + R(tau)/c``, so the received waveform is ``sin(2*pi*f0*tau(t))``. Synthesising
instead with ``sin(2*pi*f(t)*t)`` for the Doppler-shifted ``f(t)`` produces a *different*
signal whose instantaneous frequency is wrong, and a detector can look like it works on that
while being wrong on real audio.

For a straight constant-speed pass the emission time has a closed form. With ``tau``
measured from the emission-time CPA and ``T = t - tau_cpa``:

    u = (c^2 T - sqrt(c^2 v^2 T^2 + (c^2 - v^2) d^2)) / (c^2 - v^2)

which is the root of ``u + sqrt(d^2 + v^2 u^2)/c = T`` — exact, no iteration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

C_SOUND = 340.3


@dataclass
class Flyby:
    """One straight, constant-speed pass."""

    f0: float            # rest fundamental, Hz
    v: float             # speed, m/s
    d: float             # slant distance at CPA, m
    t_cpa: float         # *delayed* CPA time in the recording (when the CPA sound arrives), s
    harmonics: dict[int, float] | None = None
    #: Reference distance at which the amplitude is 1, for the 1/R envelope.
    ref_m: float = 400.0

    def amps(self) -> dict[int, float]:
        return self.harmonics or {1: 1.0, 2: 0.55, 3: 0.3, 4: 0.15}


def emission_offset(t, v: float, d: float, t_cpa: float, c: float = C_SOUND):
    """Emission time minus emission-CPA time, for receive times ``t``. Exact."""
    t = np.asarray(t, float)
    big = t - (t_cpa - d / c)
    a = c * c - v * v
    return (c * c * big - np.sqrt(c * c * v * v * big * big + a * d * d)) / a


def flyby_ratio(t, v: float, d: float, t_cpa: float, c: float = C_SOUND):
    """``f/f0`` heard at receive times ``t``."""
    u = emission_offset(t, v, d, t_cpa, c)
    r = np.sqrt(d * d + (v * u) ** 2)
    v_r = v * v * u / r                       # range rate at emission time
    return c / (c + v_r)


def flyby_range(t, v: float, d: float, t_cpa: float, c: float = C_SOUND):
    u = emission_offset(t, v, d, t_cpa, c)
    return np.sqrt(d * d + (v * u) ** 2)


def render(
    passes: list[Flyby],
    duration_s: float,
    sr: int = 4000,
    noise_db: float = -6.0,
    hum_hz: float | None = None,
    hum_level: float = 0.3,
    engine_wander: float = 0.0015,
    seed: int = 0,
) -> np.ndarray:
    """Render one or more passes over pink-ish noise.

    ``hum_hz`` adds a steady mains tone, which is what the whitening stage exists to remove —
    useful for checking that it does. ``engine_wander`` is the slow drift in propeller RPM
    that makes a real blade-pass tone wobble by a fraction of a percent; without it the
    synthetic case is unrealistically easy for a ridge tracker.
    """
    rng = np.random.default_rng(seed)
    n = int(duration_s * sr)
    ta = np.arange(n) / sr

    # pink-ish background
    w = rng.normal(0, 1, n)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1 / sr)
    W /= np.maximum(f, 20.0) ** 0.5
    bg = np.fft.irfft(W, n)
    bg /= bg.std() or 1.0

    sig = np.zeros(n)
    for p in passes:
        u = emission_offset(ta, p.v, p.d, p.t_cpa)
        tau = u + (p.t_cpa - p.d / C_SOUND)
        r = np.sqrt(p.d**2 + (p.v * u) ** 2)
        env = np.minimum(1.0, p.ref_m / np.maximum(r, 1.0))
        if engine_wander:
            k = np.cumsum(rng.normal(0, 1, n))
            k = engine_wander * k / (np.abs(k).max() + 1e-9)
            tau = tau + np.concatenate([[0.0], np.cumsum(k[1:] * np.diff(tau))])
        for h, amp in p.amps().items():
            sig += amp * env * np.sin(2 * np.pi * h * p.f0 * tau + rng.uniform(0, 2 * np.pi))

    if hum_hz:
        for h in (1, 2, 3):
            sig += (hum_level / h) * np.sin(2 * np.pi * hum_hz * h * ta + rng.uniform(0, 2 * np.pi))

    p_sig = float(np.mean(sig[np.abs(sig) > 1e-9] ** 2)) if np.any(sig) else 1.0
    y = sig + bg * np.sqrt(p_sig / 10 ** (noise_db / 10.0))
    peak = np.abs(y).max() or 1.0
    return (y / (peak * 1.05)).astype(np.float32)


def case(seed: int = 0, duration_s: float = 420.0, sr: int = 4000, noise_db: float = -6.0,
         n_passes: int = 2, hum_hz: float | None = 60.0) -> dict:
    """A known-answer detector case: a few passes with randomised but plausible geometry."""
    rng = np.random.default_rng(seed)
    passes = []
    slots = np.linspace(100.0, duration_s - 100.0, max(n_passes, 1))
    for i in range(n_passes):
        passes.append(
            Flyby(
                f0=float(rng.uniform(70.0, 160.0)),
                v=float(rng.uniform(55.0, 145.0)),
                d=float(np.exp(rng.uniform(np.log(600.0), np.log(6000.0)))),
                t_cpa=float(slots[i] + rng.uniform(-20.0, 20.0)),
            )
        )
    x = render(passes, duration_s, sr, noise_db=noise_db, hum_hz=hum_hz, seed=seed)
    return {
        "audio": x,
        "sr": sr,
        "passes": [
            {"f0": p.f0, "v": p.v, "d": p.d, "t_cpa": p.t_cpa} for p in passes
        ],
        "duration_s": duration_s,
        "noise_db": noise_db,
    }
