"""Flyover detection: a matched filter over flyby shapes, plus the classification rules.

Why a matched filter works at all, and why the axis must be logarithmic
----------------------------------------------------------------------

A tone from a source passing in a straight line at constant speed is heard as

    f(t) = f0 * g((t - t_cpa) / tau,  v / c)        with  tau = d / v

so on a **log-frequency** axis the rest frequency ``f0`` is nothing but a vertical shift and
every ``(v, tau)`` pair is one *fixed* curve. Sliding each such curve over a whitened
log-frequency spectrogram therefore scores every ``(t_cpa, f0)`` at once, as a 2-D
cross-correlation. That is `doppler-locate`'s observation and it is a good one: it turns a
four-parameter search into a bank of about a hundred convolutions.

This is a portable reimplementation. The reference uses numba and optional CUDA; here the
correlation is `scipy.signal.oaconvolve`, which overlap-adds a small kernel against a large
image and is the right algorithm for a sparse template a few hundred frames wide against an
hour-long spectrogram.

Relationship to `dopplertrack`'s detector
-----------------------------------------

`dopplertrack.tracks.detect_events` grid-searches the ideal curve and refines with
Nelder–Mead. It is the validated detector and remains AeroLocate's default. This one is a
**cross-check**: it is much faster over long recordings, and the two fail differently, which
is exactly what an automatic tool wants. Detections from both are merged by harmonic ratio.

The confidence rule is the important borrowed result
----------------------------------------------------

`doppler-locate` measured that the matched-filter score **alone** is a poor discriminator —
39 "medium or better" hits on a real recording, only 4 of which matched an ADS-B pass. What
separates a real flyover from any other sweeping sound is whether a straight-line flyby fit
follows the traced ridge closely: real passes came in at ≤ 0.5 % of the frequency, everything
else at ≥ 1.2 %. The cut is at 1 %. That rule is adopted verbatim, and so is its caveat: it
was tuned on one recording, so these confidences are optimistic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from dopplertrack.audio import Spectrogram
from dopplertrack.doppler import speed_of_sound

from ..synth.doppler_synth import flyby_ratio

#: Speeds and ``tau = d/v`` values spanning the template bank. Geometric spacing, because
#: the curve shape changes multiplicatively in both.
SPEEDS = tuple(np.round(np.geomspace(25.0, 160.0, 9), 1))
TAUS = tuple(np.round(np.geomspace(2.5, 120.0, 12), 2))
#: Template half-width in units of tau. The flat asymptotes carry no information once steady
#: tones have been whitened away, so there is nothing to gain from a longer template.
SPAN_TAU = 1.5
#: Log-frequency bin, as a fraction. 0.003 is 0.3 % — fine enough that a 1 % fit residual is
#: several bins, coarse enough to keep the image small.
LOG_STEP = 0.003
#: A source passing closer than this, or slower than this, is a road vehicle, a person or
#: machinery — not an aircraft. They make textbook Doppler curves and must be separated by
#: geometry, not by score.
MIN_AIRCRAFT_D_M = 150.0
MIN_AIRCRAFT_V_MS = 30.0
#: Fit residual relative to frequency: the real discriminator (see the module docstring).
CONF_HIGH_REL = 0.006
CONF_CUT_REL = 0.010


@dataclass
class Detection:
    t_cpa: float             # audio time of the delayed CPA, s
    f0: float                # fundamental, Hz
    v: float                 # speed, m/s
    d: float                 # CPA slant distance, m
    z: float                 # matched-filter score (robust z per frequency row)
    harmonics: list[int] = field(default_factory=lambda: [1])
    kind: str = "aircraft"   # "aircraft" | "close"
    confidence: str = "low"  # "high" | "medium" | "low"
    rms_hz: float = float("nan")
    points: int = 0
    refined: bool = False
    burst: float = 0.0       # share of +-90 s around t_cpa that is a broadband burst
    detector: str = "matched"

    @property
    def tau(self) -> float:
        return self.d / max(self.v, 1e-6)

    @property
    def f_main(self) -> float:
        return self.f0 * min(self.harmonics) if self.harmonics else self.f0

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("t_cpa", "f0", "v", "d", "z", "rms_hz", "burst"):
            v = d[k]
            d[k] = None if v is None or not np.isfinite(v) else round(float(v), 4)
        d["tau_s"] = round(self.tau, 2)
        return d


# ------------------------------------------------------------------- burst flag (ported)


def burst_mask(sp: Spectrogram, smooth_s: float = 10.0, n_sigma: float = 3.0) -> np.ndarray:
    """Frames where the whole band is loud at once.

    A vehicle passing the microphone, a door, a train: broadband energy whose engine tone
    sweeps exactly like an aircraft's. Ported from `dopplertrack` ``main`` (MIT), which added
    it after the release AeroLocate pins; see DECISIONS.md D1.
    """
    level = np.median(sp.S, axis=0)
    k = max(int(round(smooth_s / (sp.t[1] - sp.t[0]))), 1)
    smooth = np.convolve(level, np.ones(k) / k, "same")
    sigma = (np.quantile(smooth, 0.84) - np.quantile(smooth, 0.16)) / 2
    return smooth > np.median(smooth) + n_sigma * sigma


def burst_fraction(mask: np.ndarray, t: np.ndarray, t_cpa: float, half_s: float = 90.0) -> float:
    sel = (t >= t_cpa - half_s) & (t <= t_cpa + half_s)
    return float(mask[sel].mean()) if sel.any() else 0.0


# ------------------------------------------------------------------ log-frequency image


def to_log_frequency(sp: Spectrogram, fmin: float = 50.0, fmax: float = 600.0,
                     log_step: float = LOG_STEP) -> tuple[np.ndarray, np.ndarray]:
    """Resample a linear-frequency spectrogram onto a log-frequency axis."""
    fmin = max(fmin, float(sp.f[0]))
    fmax = min(fmax, float(sp.f[-1]))
    if fmax <= fmin * 1.1:
        return np.zeros((0, len(sp.t)), np.float32), np.zeros(0)
    n = int(np.log(fmax / fmin) / log_step) + 1
    lf = fmin * np.exp(np.arange(n) * log_step)
    img = np.empty((n, len(sp.t)), np.float32)
    for i, f in enumerate(lf):
        img[i] = sp.sample(sp.t, np.full(len(sp.t), f))
    return img, lf


def suppress_steady(img: np.ndarray, frames: int) -> np.ndarray:
    """Remove tones steadier than ``frames`` by subtracting a running median per row.

    Both reference implementations found this essential rather than cosmetic: intermittent
    stationary hums (107, 160 and 241 Hz in the challenge recording) otherwise attract wrong
    candidates all by themselves.
    """
    n = img.shape[1]
    if frames < 3 or n < 2 * frames:
        return img - np.median(img, axis=1, keepdims=True)
    # Block medians interpolated between block centres, rather than a true running median:
    # `scipy.signal.medfilt` over an 80-frame window on an hour-long spectrogram is minutes
    # of work for an answer that drifts slowly by construction. This is the same
    # approximation `dopplertrack.audio` uses for its whitening, for the same reason.
    w = int(frames)
    nb = int(np.ceil(n / w))
    centres = np.array([(b * w + min((b + 1) * w, n)) / 2.0 for b in range(nb)])
    blocks = np.stack([np.median(img[:, b * w:min((b + 1) * w, n)], axis=1) for b in range(nb)], axis=1)
    if nb == 1:
        return img - blocks
    idx = np.arange(n, dtype=float)
    med = np.empty_like(img, dtype=np.float32)
    for r in range(img.shape[0]):
        med[r] = np.interp(idx, centres, blocks[r])
    return img - med


# ---------------------------------------------------------------------- the template bank


@dataclass
class Template:
    v: float
    tau: float
    kernel: np.ndarray       # (rows, cols) sparse 0/1 correlation kernel
    row0: int                # kernel row of the f0 (zero-shift) line
    col0: int                # kernel column of t_cpa
    n_points: int

    @property
    def d(self) -> float:
        return self.v * self.tau


def build_templates(hop_s: float, c: float | None = None, speeds=SPEEDS, taus=TAUS,
                    log_step: float = LOG_STEP, span_tau: float = SPAN_TAU) -> list[Template]:
    c = speed_of_sound() if c is None else c
    out: list[Template] = []
    for v in speeds:
        for tau in taus:
            half = float(np.clip(span_tau * tau, 8.0, 90.0))
            K = int(round(half / hop_s))
            if K < 2:
                continue
            k = np.arange(-K, K + 1)
            r = flyby_ratio(k * hop_s, v, v * tau, 0.0, c)
            dl = np.rint(np.log(r) / log_step).astype(int)
            rows = dl.max() - dl.min() + 1
            kern = np.zeros((rows, len(k)), np.float32)
            kern[dl - dl.min(), np.arange(len(k))] = 1.0
            out.append(Template(float(v), float(tau), kern, int(-dl.min()), K, len(k)))
    return out


#: Time frames per FFT chunk. Bounds the memory of the shared image transform; chunks
#: overlap by the widest kernel so no detection is lost at a seam.
CHUNK_FRAMES = 4096


def _scan_chunk(img: np.ndarray, templates: list[Template], workers: int) -> tuple[np.ndarray, np.ndarray]:
    """Best template response over one time chunk, reusing a single image transform.

    The obvious implementation calls ``oaconvolve`` once per template, which re-transforms
    the *image* 108 times — and the image is three orders of magnitude larger than the
    kernel. Transforming it once and reusing it across the whole bank is the entire
    optimisation; measured at 15x on a 7-minute recording.
    """
    import scipy.fft as sfft

    rows, cols = img.shape
    kr = max(t.kernel.shape[0] for t in templates)
    kc = max(t.kernel.shape[1] for t in templates)
    R = sfft.next_fast_len(rows + kr)
    C = sfft.next_fast_len(cols + kc)
    f_img = sfft.rfft2(img.astype(np.float32), s=(R, C), workers=workers)

    best = np.full((rows, cols), -np.inf, np.float32)
    which = np.zeros((rows, cols), np.int16)
    for i, tpl in enumerate(templates):
        # flip the kernel so a convolution computes a cross-correlation
        kern = np.ascontiguousarray(tpl.kernel[::-1, ::-1], dtype=np.float32)
        f_k = sfft.rfft2(kern, s=(R, C), workers=workers)
        full = sfft.irfft2(f_img * f_k, s=(R, C), workers=workers)
        r0 = (tpl.kernel.shape[0] - 1) // 2
        c0 = (tpl.kernel.shape[1] - 1) // 2
        resp = full[r0:r0 + rows, c0:c0 + cols] / max(tpl.n_points, 1)
        np.copyto(which, np.int16(i), where=resp > best)
        np.maximum(best, resp.astype(np.float32), out=best)
    return best, which


def scan(img: np.ndarray, templates: list[Template], workers: int | None = None
         ) -> tuple[np.ndarray, np.ndarray]:
    """Best template response at every ``(log-frequency, time)`` cell.

    Returns ``(z, which)``: the response standardised per frequency row, and the index of the
    winning template. Standardising per row matters because the noise floor of a whitened
    spectrogram is not flat across the band — an un-normalised peak just finds the loudest
    row and reports it as a flyover.
    """
    import os

    if not img.size or not templates:
        return np.zeros(img.shape, np.float32), np.zeros(img.shape, np.int16)
    workers = workers or min(os.cpu_count() or 4, 8)
    rows, cols = img.shape
    margin = max(t.kernel.shape[1] for t in templates)

    if cols <= CHUNK_FRAMES:
        best, which = _scan_chunk(img, templates, workers)
    else:
        best = np.full(img.shape, -np.inf, np.float32)
        which = np.zeros(img.shape, np.int16)
        step = CHUNK_FRAMES - 2 * margin
        if step < margin:
            step = CHUNK_FRAMES // 2
        for a in range(0, cols, step):
            lo = max(a - margin, 0)
            hi = min(a + step + margin, cols)
            b, w = _scan_chunk(img[:, lo:hi], templates, workers)
            # keep only the interior of the chunk, where the correlation saw full support
            ka = a - lo
            kb = min(a + step, cols) - lo
            best[:, a:a + (kb - ka)] = b[:, ka:kb]
            which[:, a:a + (kb - ka)] = w[:, ka:kb]

    med = np.median(best, axis=1, keepdims=True)
    mad = np.median(np.abs(best - med), axis=1, keepdims=True)
    z = (best - med) / np.maximum(1.4826 * mad, 1e-6)
    return z.astype(np.float32), which


def peaks(z: np.ndarray, lf: np.ndarray, t: np.ndarray, which: np.ndarray,
          templates: list[Template], threshold: float = 8.0, max_n: int = 400,
          min_sep_s: float = 20.0) -> list[Detection]:
    """Local maxima of the response surface, as raw detections."""
    from scipy.ndimage import maximum_filter

    if not z.size:
        return []
    dt = float(t[1] - t[0]) if len(t) > 1 else 1.0
    fw = max(3, int(0.04 / LOG_STEP))                         # +-4 % in frequency
    tw = max(3, int(min_sep_s / max(dt, 1e-6)))
    local = maximum_filter(z, size=(fw, tw))
    hits = np.argwhere((z >= threshold) & (z >= local))
    if not len(hits):
        return []
    order = np.argsort(-z[hits[:, 0], hits[:, 1]])[:max_n]
    out: list[Detection] = []
    for i, j in hits[order]:
        tpl = templates[int(which[i, j])]
        out.append(
            Detection(
                t_cpa=float(t[j]), f0=float(lf[i]), v=tpl.v, d=tpl.d,
                z=float(z[i, j]), harmonics=[1], detector="matched",
            )
        )
    return out


# ------------------------------------------------------------- merging and classification


def classify(det: Detection) -> str:
    """Aircraft pass well above the microphone; other sources pass within tens of metres.

    `doppler-locate`'s rule, kept because it is geometric rather than score-based: a truck
    at 30 m and 15 m/s produces a textbook Doppler sweep, and no amount of spectral quality
    distinguishes it from an aeroplane. Only the fitted distance and speed do.
    """
    return "aircraft" if det.d >= MIN_AIRCRAFT_D_M and det.v >= MIN_AIRCRAFT_V_MS else "close"


def confidence(det: Detection, z_threshold: float = 8.0) -> str:
    """`doppler-locate`'s calibrated rule. See the module docstring for the measurement."""
    if det.kind != "aircraft" or not det.refined or det.points < 40:
        return "low"
    rel = det.rms_hz / max(det.f_main, 1e-6)
    if not np.isfinite(rel) or rel > CONF_CUT_REL:
        return "low"
    if (det.z >= z_threshold + 5 and rel <= CONF_HIGH_REL) or len(det.harmonics) >= 3:
        return "high"
    return "medium"


def merge_components(dets: list[Detection]) -> list[Detection]:
    """One aircraft shows several tonal components; merge them into the strongest.

    A PC-12 shows a 113 Hz blade-pass tone *and* a 141 Hz 5:4 shaft harmonic, and independent
    fits of the two disagree by around 20 s in CPA time. Merging by small-integer frequency
    ratio within ``max(25 s, tau/2)`` is `doppler-locate`'s remedy, and without it one
    aircraft becomes two or three "events" that then fail to agree on a location.
    """
    order = sorted(dets, key=lambda d: (-(d.kind == "aircraft"), -d.refined, -d.z))
    keep: list[Detection] = []
    for d in order:
        home = None
        for k in keep:
            if abs(d.t_cpa - k.t_cpa) > max(25.0, 0.5 * k.tau):
                continue
            q = d.f_main / max(k.f_main, 1e-9)
            if any(abs(q - a / b) < 0.04 * q for a in range(1, 7) for b in range(1, 7)):
                home = k
                break
        if home is None:
            keep.append(d)
            continue
        home.z = max(home.z, d.z)
        n = d.f_main / max(home.f0, 1e-9)
        if abs(n - round(n)) < 0.03 * n and 1 <= round(n) <= 6:
            home.harmonics = sorted(set(home.harmonics) | {int(round(n))})
    return keep


#: A ridge frame dimmer than this (whitened dB) carries no information about where the tone
#: is, so it must not enter the residual. Same threshold `dopplertrack`'s ridge scorer uses.
RIDGE_MIN_DB = 3.0


def _ridge_residual(sp: Spectrogram, ef, c: float) -> tuple[float, int]:
    """RMS deviation, in Hz, of a fitted curve from the ridge actually traced — measured
    only where the ridge means something.

    The naive version of this compared the model against the Viterbi ridge across the whole
    fit window and reported 12 % relative residual on a *perfectly recovered* synthetic pass,
    which would have been graded "low confidence". The ridge tracer necessarily returns a
    path for every frame, including the long quiet stretches either side of the pass where it
    simply wanders, and those frames dominated the RMS.

    Two restrictions fix it, and both are physically motivated rather than fitted:

    * **Brightness.** Only frames where the ridge is at least ``RIDGE_MIN_DB`` above the
      whitened floor carry a measurable tone.
    * **The sweep.** Only within ``±1.5 tau`` of the CPA does the curve bend; its flat
      asymptotes fit any steady tone and so constrain nothing. This is the same reasoning as
      `dopplertrack`'s sweep weighting.
    """
    from dopplertrack.doppler import ideal_curve
    from dopplertrack.tracks import local_whiten, ridge

    try:
        win = local_whiten(
            sp.crop(ef.t_start, ef.t_end, max(ef.f_post * 0.8, float(sp.f[0])),
                    min(ef.f_pre * 1.25, float(sp.f[-1])))
        )
        if len(win.t) < 10 or len(win.f) < 5:
            return float("nan"), 0
        fr = ridge(win)
        model = ideal_curve(win.t, ef.f0, ef.v, ef.d, ef.t_cpa_emit, c=c)
        bright = win.sample(win.t, fr)
        tau = ef.d / max(ef.v, 1e-6)
        near = np.abs(win.t - ef.t_cpa) <= max(1.5 * tau, 10.0)
        ok = np.isfinite(model) & np.isfinite(fr) & (bright >= RIDGE_MIN_DB) & near
        if ok.sum() < 10:
            return float("nan"), int(ok.sum())
        return float(np.sqrt(np.mean((model[ok] - fr[ok]) ** 2))), int(ok.sum())
    except Exception:                                          # noqa: BLE001
        return float("nan"), 0


#: Most detections to refit. Each refit is a grid search plus Nelder–Mead and costs seconds;
#: beyond the dozen strongest peaks the yield is spurious harmonics anyway.
MAX_REFINE = 12
#: Half-width of the refit window. The ideal-curve fit searches ±30 s of CPA time and ±12 Hz
#: of fundamental internally, so a wider window buys nothing and costs linearly.
REFIT_HALF_S = 90.0


def _refit_one(job):
    """Worker: refit one detection on a pre-cropped window. Must be importable (spawn)."""
    win, det, c, t0, t1, f_lo, f_hi = job
    from dopplertrack.tracks import fit_event

    try:
        ef = fit_event(
            win, t0, t1, f_lo, f_hi, c=c, harmonics=1,
            init=(det.f0, det.v, det.d, det.t_cpa - det.d / c),
            v_bounds=(15.0, 220.0), d_bounds=(50.0, 20000.0),
        )
    except Exception:                                          # noqa: BLE001
        return None
    rms, pts = _ridge_residual(win, ef, c)
    return (float(ef.t_cpa), float(ef.f0), float(ef.v), float(ef.d), rms, pts)


def refine_with_fit(dets: list[Detection], sp: Spectrogram, c: float | None = None,
                    half_s: float = REFIT_HALF_S, workers: int | None = None,
                    max_refine: int = MAX_REFINE) -> list[Detection]:
    """Refit each detection with `dopplertrack`'s ideal-curve fit and measure the residual.

    The residual against the traced ridge is what the confidence rule needs, so this stage is
    not optional polish — an unrefined detection can only ever be graded "low".

    It is also, by a wide margin, the most expensive stage: measured at 174 s of a 180 s
    detector run, twelve fits at about 14 s each, against 5 s for the whole 108-template
    correlation. So the fits run in a process pool, each worker receiving only the small
    spectrogram crop it needs rather than the whole hour. `doppler-locate` reached the same
    conclusion ("fits now run in a spawned process pool") from the same measurement.

    The pool uses **spawn**, not fork: FFT and BLAS thread pools have already run in this
    process by the time detection finishes, and forking after that is unsafe.
    """
    import multiprocessing as mp
    import os
    from concurrent.futures import ProcessPoolExecutor

    c = speed_of_sound() if c is None else c
    order = sorted(range(len(dets)), key=lambda i: -dets[i].z)
    chosen = set(order[:max_refine])

    jobs: list[tuple] = []
    idx: list[int] = []
    out: list[Detection] = list(dets)
    for i, d in enumerate(dets):
        if i not in chosen:
            continue
        t0 = max(d.t_cpa - half_s, float(sp.t[0]))
        t1 = min(d.t_cpa + half_s, float(sp.t[-1]))
        if t1 - t0 < 20.0:
            continue
        f_lo = max(d.f0 * 0.75, float(sp.f[0]))
        f_hi = min(d.f0 * 1.35, float(sp.f[-1]))
        # fit_event internally crops to [t_start - 30, t_end + 30] and pads the band, so the
        # window handed to the worker must already contain that margin
        pad = 0.3 * (f_hi - f_lo)
        win = sp.crop(t0 - 35, t1 + 35, max(f_lo - pad, float(sp.f[0])),
                      min(f_hi + pad, float(sp.f[-1])))
        if len(win.t) < 20 or len(win.f) < 8:
            continue
        jobs.append((win, d, c, t0, t1, f_lo, f_hi))
        idx.append(i)

    if not jobs:
        return out

    workers = workers or min(os.cpu_count() or 4, 8, len(jobs))
    results: list
    if workers <= 1 or len(jobs) == 1:
        results = [_refit_one(j) for j in jobs]
    else:
        try:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(workers, mp_context=ctx) as ex:
                results = list(ex.map(_refit_one, jobs, chunksize=1))
        except Exception:                                      # noqa: BLE001
            results = [_refit_one(j) for j in jobs]

    # strict: `idx` and `results` are built in lockstep, so a length mismatch is a bug
    # in this function rather than something to silently truncate.
    for i, res in zip(idx, results, strict=True):
        if res is None:
            continue
        t_cpa, f0, v, d_m, rms, pts = res
        base = dets[i]
        nd = Detection(
            t_cpa=t_cpa, f0=f0, v=v, d=d_m, z=base.z, harmonics=list(base.harmonics),
            rms_hz=rms, points=pts, refined=True, detector=base.detector,
        )
        nd.kind = classify(nd)
        nd.confidence = confidence(nd)
        out[i] = nd
    return out


def detect_matched(sp: Spectrogram, fmin: float = 50.0, fmax: float = 600.0,
                   threshold: float = 8.0, c: float | None = None,
                   log=lambda _m: None) -> list[Detection]:
    """Full matched-filter detection on a whitened spectrogram."""
    img, lf = to_log_frequency(sp, fmin, fmax)
    if not img.size:
        return []
    hop = float(sp.t[1] - sp.t[0]) if len(sp.t) > 1 else 0.25
    img = suppress_steady(img, int(round(20.0 / hop)))
    img = np.maximum(img, 0.0)
    templates = build_templates(hop, c)
    log(f"  matched filter: {len(templates)} templates over a {img.shape[0]}x{img.shape[1]} image")
    z, which = scan(img, templates)
    raw = peaks(z, lf, sp.t, which, templates, threshold=threshold)
    log(f"  matched filter: {len(raw)} raw peaks above z={threshold}")
    merged = merge_components(raw)
    refined = refine_with_fit(merged, sp, c)
    final = merge_components(refined)
    mask = burst_mask(sp)
    for d in final:
        d.burst = burst_fraction(mask, sp.t, d.t_cpa)
        d.kind = classify(d)
        d.confidence = confidence(d, threshold)
    final.sort(key=lambda d: -d.z)
    return final
