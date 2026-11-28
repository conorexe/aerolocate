"""Synthetic ENF data, for validating extraction and matching end to end.

The point of a synthetic case is that the answer is known exactly, so a failure is
unambiguous. Two generators:

* :func:`reference_series` — a plausible grid-frequency walk. Real ENF is not white noise: the
  grid has inertia, so the frequency is strongly autocorrelated over tens of seconds and
  wanders within roughly ±50 mHz of nominal. An AR(1) walk with a slow mean reversion
  reproduces that well enough to test a matcher, and reproducing it badly (white noise) would
  make matching *easier* than reality rather than harder.
* :func:`render_hum` — audio whose mains component follows a given frequency series exactly,
  with harmonics, amplitude wander and a controllable noise floor.

The phase is the integral of the frequency, not ``2*pi*f(t)*t``. That distinction is the whole
test: with the naive form the instantaneous frequency is ``f + t*df/dt``, which is a different
signal, and an extractor can appear to work on it while being wrong on real audio.
"""

from __future__ import annotations

import numpy as np


def reference_series(
    duration_s: float,
    step_s: float = 1.0,
    nominal: float = 50.0,
    sigma_mhz: float = 20.0,
    tau_s: float = 60.0,
    t0_unix: float = 1_700_000_000.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """``(unix_times, frequencies_hz)`` for a plausible grid-frequency walk.

    ``sigma_mhz`` is the stationary standard deviation and ``tau_s`` the mean-reversion time
    constant of an Ornstein–Uhlenbeck process — the simplest model with the right
    autocorrelation structure.
    """
    rng = np.random.default_rng(seed)
    n = max(int(duration_s / step_s), 2)
    t = t0_unix + np.arange(n) * step_s
    a = np.exp(-step_s / tau_s)
    noise_sd = (sigma_mhz / 1000.0) * np.sqrt(1.0 - a * a)
    dev = np.zeros(n)
    for i in range(1, n):
        dev[i] = a * dev[i - 1] + rng.normal(0.0, noise_sd)
    return t, nominal + dev


def render_hum(
    freq_t: np.ndarray,
    freq_hz: np.ndarray,
    sr: int = 1200,
    start_s: float = 0.0,
    duration_s: float | None = None,
    harmonics: dict[int, float] | None = None,
    snr_db: float = 10.0,
    seed: int = 0,
) -> np.ndarray:
    """Audio whose mains component follows ``freq_hz`` over ``freq_t`` (seconds or unix).

    ``snr_db`` is the hum's power relative to the broadband noise floor. Real recordings of
    a quiet room sit around +10 to +30 dB; a windy outdoor recording can be negative, which
    is why the extractor has an explicit per-frame SNR gate.
    """
    rng = np.random.default_rng(seed)
    harmonics = harmonics or {1: 1.0, 2: 0.35, 3: 0.5, 4: 0.12}
    t_rel = np.asarray(freq_t, float) - float(freq_t[0])
    total = float(duration_s if duration_s is not None else t_rel[-1] - start_s)
    n = max(int(total * sr), 2)
    ta = start_s + np.arange(n) / sr
    f = np.interp(ta, t_rel, np.asarray(freq_hz, float))

    # phase = 2*pi * integral f dt. Cumulative-trapezoid, so the phase is exact to O(dt^2);
    # using 2*pi*f*t instead would synthesise a different signal entirely.
    dphi = 2 * np.pi * f / sr
    phase = np.concatenate([[0.0], np.cumsum(0.5 * (dphi[1:] + dphi[:-1]))])

    # slow amplitude wander: a fridge compressor cycling, a lamp dimming
    env = 1.0 + 0.15 * np.sin(2 * np.pi * ta / 173.0) + 0.08 * np.sin(2 * np.pi * ta / 47.0)
    x = np.zeros(n)
    for h, amp in harmonics.items():
        x += amp * env * np.sin(h * phase + rng.uniform(0, 2 * np.pi))

    p_sig = float(np.mean(x**2))
    noise = rng.normal(0.0, 1.0, n)
    noise /= np.std(noise) or 1.0
    noise *= np.sqrt(p_sig / 10 ** (snr_db / 10.0))
    y = x + noise
    peak = np.abs(y).max() or 1.0
    return (y / (peak * 1.05)).astype(np.float32)


def case(
    duration_s: float = 600.0,
    nominal: float = 50.0,
    sr: int = 1200,
    offset_into_reference_s: float = 3600.0,
    reference_hours: float = 3.0,
    snr_db: float = 10.0,
    seed: int = 0,
) -> dict:
    """A complete known-answer ENF case.

    Returns the reference series, the rendered audio and the true UTC start of the recording,
    so a test can assert on the recovered offset directly.
    """
    ref_t, ref_f = reference_series(reference_hours * 3600.0, 1.0, nominal, seed=seed)
    rec = render_hum(
        ref_t, ref_f, sr=sr, start_s=offset_into_reference_s, duration_s=duration_s,
        snr_db=snr_db, seed=seed + 1,
    )
    return {
        "reference_t": ref_t,
        "reference_f": ref_f,
        "audio": rec,
        "sr": sr,
        "nominal": nominal,
        "true_start_unix": float(ref_t[0] + offset_into_reference_s),
        "duration_s": duration_s,
        "snr_db": snr_db,
    }
