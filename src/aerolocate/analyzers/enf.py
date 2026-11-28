"""Electrical Network Frequency — timestamping from mains hum and light flicker.

What ENF genuinely delivers, and what it does not
-------------------------------------------------

ENF gives **time**, not position. The grid frequency wanders by a few tens of millihertz in a
pattern that is near-identical across a whole synchronous interconnection and essentially
unique in time, so matching a recording's hum against a reference series timestamps it —
often to the second. It does **not** say where you were, with one coarse exception: the
nominal frequency (50 vs 60 Hz) splits the world roughly in half, and if references for
several grids are available, which one matches identifies the interconnection.

This module is written conservatively because ENF is the easiest technique in this project to
oversell. It reports which of three modes produced its answer:

1. ``reference`` — matched against a user-supplied series. The accurate path, and the only one
   the accuracy target is stated against.
2. ``grid-api`` — matched against an open grid-operator API (GB/NESO, Nordic/Fingrid,
   Denmark/Energi Data Service). Same accuracy, limited to those grids and date ranges.
3. ``identify`` — no reference available: nominal frequency plus harmonic structure only,
   yielding a coarse regional prior. **This is what most inputs will get.** North America has
   no free continuous archive known to this project, so a 60 Hz recording normally lands here.

Extraction
----------

Three signal paths, all reduced to "frequency of the mains component versus time":

* **Audio.** Bandpass each harmonic of the nominal, then estimate instantaneous frequency two
  ways and cross-check: a zero-padded STFT peak refined by quadratic interpolation, and the
  derivative of the Hilbert analytic phase. They fail differently — the STFT peak is robust to
  interference but quantised, the phase estimator is precise but derailed by a competing tone
  in the band — so their disagreement is a usable quality signal rather than a nuisance.
  Harmonics are combined by SNR after dividing out the harmonic number; the third harmonic of
  mains hum is very often cleaner than the fundamental.

* **Video, rolling shutter.** Per-row mean luminance gives an effective sample rate of
  ``fps x rows`` — tens of kilohertz — which puts the 2f illumination component far below
  Nyquist and recoverable directly. This is the path that makes ENF work on ordinary video.

* **Video, frame flicker.** Mean luminance per frame is sampled at ``fps``, far below 2f, so
  the component is **aliased**. The alias is at ``|2f - round(2f/fps) * fps|``, and the module
  solves for it explicitly. Note the trap: at exactly 30 fps, 120 Hz aliases to DC and is
  invisible; the technique only works when the ratio is non-integer (29.97 fps puts it at
  0.12 Hz). The module checks this and declines rather than returning noise.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.signal as ss

from ..context import RunContext
from ..evidence import Evidence, EvidenceKind, TimeEvidence, TimeWindow
from ..media import ENF_SR, MediaBundle
from ..regions import mains_frequency_countries
from .base import Hints, register, skipped

#: Analysis window for instantaneous-frequency estimation. ENF wanders slowly (the grid's
#: inertia is measured in seconds), so a long window costs nothing in time resolution and
#: buys a great deal of frequency resolution.
WINDOW_S = 8.0
HOP_S = 1.0
#: Zero-padding factor for the STFT. 8 s at x4 gives 0.031 Hz bins before interpolation.
ZERO_PAD = 4
#: Half-width of the band kept around each harmonic, Hz. Wide enough for any real grid
#: excursion (±0.5 Hz is already a major disturbance), narrow enough to reject neighbours.
BAND_HALF_HZ = 1.0
#: Below this SNR (dB, peak over band median) a frame carries no usable frequency estimate.
MIN_SNR_DB = 6.0
#: Two independent estimators disagreeing by more than this are not measuring the same thing.
MAX_ESTIMATOR_DISAGREE_HZ = 0.05
#: Minimum normalised correlation for a match to be acted on. See the acceptance comment in
#: ``ENFAnalyzer.run`` for the measurements behind this and ``MAX_MATCH_P``.
MIN_MATCH_R = 0.90
#: ... and the maximum tail p-value.
MAX_MATCH_P = 0.10


@dataclass
class ENFSeries:
    """Extracted mains frequency against time."""

    t: np.ndarray                 # seconds from the start of the analysed media
    f: np.ndarray                 # estimated mains frequency, Hz (nan where unusable)
    snr_db: np.ndarray
    nominal: float
    source: str                   # "audio" | "rolling-shutter" | "frame-flicker"
    harmonics_used: list[int] = field(default_factory=list)
    disagreement_hz: float = float("nan")

    @property
    def coverage(self) -> float:
        return float(np.isfinite(self.f).mean()) if len(self.f) else 0.0

    @property
    def std_mhz(self) -> float:
        ok = np.isfinite(self.f)
        return float(np.std(self.f[ok]) * 1000.0) if ok.sum() > 2 else float("nan")

    def detrended(self) -> tuple[np.ndarray, np.ndarray]:
        """Finite samples with the mean removed — what matching actually correlates.

        The mean is removed because a recording's absolute frequency offset carries no
        timing information (and may be biased by the extractor), whereas the *fluctuation*
        is the fingerprint.
        """
        ok = np.isfinite(self.f)
        return self.t[ok], self.f[ok] - np.mean(self.f[ok])

    def summary_dict(self) -> dict:
        return {
            "nominal_hz": self.nominal,
            "source": self.source,
            "harmonics_used": self.harmonics_used,
            "samples": int(len(self.f)),
            "coverage": round(self.coverage, 3),
            "std_mhz": None if not np.isfinite(self.std_mhz) else round(self.std_mhz, 2),
            "estimator_disagreement_hz": (
                None if not np.isfinite(self.disagreement_hz) else round(self.disagreement_hz, 5)
            ),
            "duration_s": float(self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0,
        }


# ------------------------------------------------------------------------------- estimators


def _frames(n: int, sr: float, window_s: float, hop_s: float):
    w = int(round(window_s * sr))
    h = max(1, int(round(hop_s * sr)))
    if n < w:
        return np.empty(0, int), w, h
    return np.arange(0, n - w + 1, h), w, h


def stft_peak_frequency(x: np.ndarray, sr: float, centre_hz: float,
                        window_s: float = WINDOW_S, hop_s: float = HOP_S,
                        band_half_hz: float = BAND_HALF_HZ, zero_pad: int = ZERO_PAD):
    """Per-frame peak frequency near ``centre_hz`` by quadratic interpolation.

    Interpolation is on the **log** magnitude, which is the exact correction for a Gaussian
    peak and a very good one for a Hann-windowed sinusoid; on linear magnitude the estimate
    is biased towards the bin centre.
    """
    starts, w, _ = _frames(len(x), sr, window_s, hop_s)
    if not len(starts):
        return np.empty(0), np.empty(0), np.empty(0)
    win = ss.windows.hann(w, sym=False)
    nfft = int(2 ** np.ceil(np.log2(w * zero_pad)))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    lo = np.searchsorted(freqs, centre_hz - band_half_hz)
    hi = np.searchsorted(freqs, centre_hz + band_half_hz)
    if hi - lo < 3:
        return np.empty(0), np.empty(0), np.empty(0)

    out_f = np.full(len(starts), np.nan)
    out_snr = np.full(len(starts), np.nan)
    t = (starts + w / 2.0) / sr
    # a wider band for the noise floor, so the reference is the neighbourhood not the peak
    nlo = np.searchsorted(freqs, centre_hz - 5 * band_half_hz)
    nhi = np.searchsorted(freqs, centre_hz + 5 * band_half_hz)
    for i, s in enumerate(starts):
        seg = x[s:s + w] * win
        mag = np.abs(np.fft.rfft(seg, nfft))
        band = mag[lo:hi]
        k = int(np.argmax(band)) + lo
        if k <= 0 or k >= len(mag) - 1:
            continue
        a, b, c = (np.log(max(mag[j], 1e-30)) for j in (k - 1, k, k + 1))
        den = a - 2 * b + c
        delta = 0.5 * (a - c) / den if den != 0 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
        out_f[i] = freqs[k] + delta * (freqs[1] - freqs[0])
        floor = np.median(mag[nlo:nhi]) if nhi > nlo else np.median(mag)
        out_snr[i] = 20.0 * np.log10(max(mag[k], 1e-30) / max(floor, 1e-30))
    return t, out_f, out_snr


def hilbert_frequency(x: np.ndarray, sr: float, centre_hz: float,
                      window_s: float = WINDOW_S, hop_s: float = HOP_S,
                      band_half_hz: float = BAND_HALF_HZ):
    """Per-frame mean frequency from the derivative of the Hilbert analytic phase.

    Precise when the band holds one dominant tone, and wrong when it does not — which is why
    it is only ever used as a cross-check on the STFT estimate, never alone.
    """
    nyq = sr / 2.0
    lo = max(centre_hz - band_half_hz, 0.5) / nyq
    hi = min(centre_hz + band_half_hz, nyq - 0.5) / nyq
    if not (0 < lo < hi < 1):
        return np.empty(0), np.empty(0)
    sos = ss.butter(4, [lo, hi], btype="band", output="sos")
    y = ss.sosfiltfilt(sos, x)
    phase = np.unwrap(np.angle(ss.hilbert(y)))
    inst = np.diff(phase) * sr / (2 * np.pi)
    starts, w, _ = _frames(len(inst), sr, window_s, hop_s)
    if not len(starts):
        return np.empty(0), np.empty(0)
    t = (starts + w / 2.0) / sr
    # the median rejects the phase-unwrapping spikes a momentary fade produces
    f = np.array([np.median(inst[s:s + w]) for s in starts])
    return t, f


def extract_from_audio(x: np.ndarray, sr: float, nominal: float,
                       harmonics: tuple[int, ...] = (1, 2, 3),
                       window_s: float = WINDOW_S, hop_s: float = HOP_S) -> ENFSeries:
    """Combine harmonics into one mains-frequency series, SNR-weighted."""
    ests: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    disagreements: list[float] = []
    for h in harmonics:
        centre = nominal * h
        if centre > sr / 2.0 - 2 * BAND_HALF_HZ:
            continue
        t, f, snr = stft_peak_frequency(x, sr, centre, window_s, hop_s, BAND_HALF_HZ * h)
        if not len(t):
            continue
        th, fh = hilbert_frequency(x, sr, centre, window_s, hop_s, BAND_HALF_HZ * h)
        if len(th) == len(t) and len(th):
            ok = np.isfinite(f) & np.isfinite(fh) & (snr >= MIN_SNR_DB)
            if ok.sum() > 3:
                disagreements.append(float(np.median(np.abs(f[ok] - fh[ok])) / h))
        good = np.isfinite(f) & (snr >= MIN_SNR_DB)
        f = np.where(good, f, np.nan)
        ests.append((h, t, f / h, np.where(good, snr, np.nan)))

    if not ests:
        return ENFSeries(np.empty(0), np.empty(0), np.empty(0), nominal, "audio", [])

    t = ests[0][1]
    n = min(len(e[1]) for e in ests)
    t = t[:n]
    F = np.stack([e[2][:n] for e in ests])
    S = np.stack([e[3][:n] for e in ests])
    w = np.where(np.isfinite(F) & np.isfinite(S), np.maximum(S, 0.0), 0.0)
    tot = w.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(tot > 0, np.nansum(np.where(w > 0, F * w, 0.0), axis=0) / np.maximum(tot, 1e-9), np.nan)
    snr = np.nanmax(np.where(np.isfinite(S), S, -np.inf), axis=0)
    snr = np.where(np.isfinite(snr), snr, np.nan)
    return ENFSeries(
        t, f, snr, nominal, "audio",
        [e[0] for e in ests],
        float(np.median(disagreements)) if disagreements else float("nan"),
    )


def alias_frequency(target_hz: float, sample_rate: float) -> float:
    """Where ``target_hz`` lands after sampling at ``sample_rate``.

    Frame-rate flicker extraction lives or dies on this: at exactly 30 fps the 120 Hz
    illumination component aliases to 0 Hz and is simply invisible.
    """
    k = round(target_hz / sample_rate)
    return abs(target_hz - k * sample_rate)


def extract_from_video(bundle: MediaBundle, nominal: float, max_seconds: float | None = 600.0,
                       ctx: RunContext | None = None) -> ENFSeries:
    """Try rolling shutter first, then frame flicker."""
    from .. import media

    log = ctx.log if ctx else (lambda _m: None)
    try:
        rows, sr_rows = media.row_luminance(bundle.info.path, max_seconds=max_seconds)
        if len(rows) > sr_rows * 20:
            rows = rows - np.mean(rows)
            # the illumination component is at 2f: a lamp is as bright on both half-cycles
            series = extract_from_audio(
                rows.astype(float), sr_rows, nominal * 2.0, harmonics=(1,),
                window_s=max(WINDOW_S, 4.0),
            )
            if series.coverage > 0.2:
                return ENFSeries(
                    series.t, series.f / 2.0, series.snr_db, nominal, "rolling-shutter",
                    [2], series.disagreement_hz,
                )
            log("  ENF: rolling-shutter extraction found no stable 2f component")
    except Exception as exc:                                       # noqa: BLE001
        log(f"  ENF: rolling-shutter path unavailable ({type(exc).__name__}: {exc})")

    try:
        lum, fps = media.frame_luminance(bundle.info.path, max_seconds=max_seconds)
    except Exception as exc:                                       # noqa: BLE001
        log(f"  ENF: frame-luminance path unavailable ({type(exc).__name__}: {exc})")
        return ENFSeries(np.empty(0), np.empty(0), np.empty(0), nominal, "frame-flicker", [])

    target = 2.0 * nominal
    alias = alias_frequency(target, fps)
    if alias < 0.05 or alias > fps / 2 - 0.05:
        log(
            f"  ENF: at {fps:.3f} fps the {target:.0f} Hz flicker aliases to {alias:.3f} Hz, "
            "which is indistinguishable from DC or Nyquist — frame flicker cannot work here"
        )
        return ENFSeries(np.empty(0), np.empty(0), np.empty(0), nominal, "frame-flicker", [])
    lum = lum - np.mean(lum)
    s = extract_from_audio(lum.astype(float), fps, alias, harmonics=(1,), window_s=60.0, hop_s=5.0)
    # a deviation of df in the mains shows as 2*df at the alias, with a sign set by which
    # side of the fps multiple the component falls on
    k = round(target / fps)
    sign = 1.0 if target - k * fps >= 0 else -1.0
    f = nominal + sign * (s.f - alias) / 2.0
    return ENFSeries(s.t, f, s.snr_db, nominal, "frame-flicker", [2], s.disagreement_hz)


def identify_nominal(x: np.ndarray, sr: float) -> tuple[float, float, dict]:
    """Decide 50 vs 60 Hz from harmonic energy. ``(nominal, confidence, detail)``.

    Energy is compared against the local noise floor at each harmonic rather than in
    absolute terms, so a recording with a strong unrelated low-frequency rumble does not
    simply elect whichever nominal sits nearer the rumble.
    """
    def harmonic_score(f0: float) -> tuple[float, list[float]]:
        per = []
        for h in (1, 2, 3):
            c = f0 * h
            if c > sr / 2 - 3:
                continue
            nfft = int(2 ** np.ceil(np.log2(min(len(x), int(sr * 16)))))
            if nfft < 64:
                return 0.0, []
            seg = x[: nfft] * ss.windows.hann(min(nfft, len(x)), sym=False)[: nfft]
            mag = np.abs(np.fft.rfft(seg, nfft))
            fr = np.fft.rfftfreq(nfft, 1.0 / sr)
            band = (fr >= c - 0.6) & (fr <= c + 0.6)
            ref = ((fr >= c - 6) & (fr <= c - 1.5)) | ((fr >= c + 1.5) & (fr <= c + 6))
            if band.sum() == 0 or ref.sum() == 0:
                continue
            per.append(float(20 * np.log10(max(mag[band].max(), 1e-30) / max(np.median(mag[ref]), 1e-30))))
        return (float(np.sum(per)) if per else 0.0), per

    s50, p50 = harmonic_score(50.0)
    s60, p60 = harmonic_score(60.0)
    detail = {
        "harmonic_snr_db_50": [round(v, 2) for v in p50],
        "harmonic_snr_db_60": [round(v, 2) for v in p60],
        "total_50": round(s50, 2),
        "total_60": round(s60, 2),
    }
    nominal = 50.0 if s50 >= s60 else 60.0
    margin = abs(s50 - s60)
    # a 6 dB summed margin is a clear call; below that it is a guess and is reported as one
    conf = float(np.clip(margin / 12.0, 0.0, 0.95))
    return nominal, conf, detail


# --------------------------------------------------------------------------------- matching


@dataclass
class ENFMatch:
    #: Reference-clock (UTC) time corresponding to **media time zero**, i.e. the first sample
    #: of the recording. Not the first sample of the *extracted series*: the first analysis
    #: frame is centred half a window in, and conflating the two is a bias of exactly
    #: ``WINDOW_S / 2`` — 4 s with the default window, which a synthetic test caught.
    offset_s: float
    r: float                   # peak normalised correlation
    p: float                   # fraction of guard-excluded offsets scoring at least as well
    n_overlap: int
    resolution_s: float
    mode: str

    def window(self, duration_s: float) -> TimeWindow:
        half = max(self.resolution_s, 1.0)
        return TimeWindow(self.offset_s - half, self.offset_s + duration_s + half, p=self.p,
                          label=f"enf:{self.mode}")


def match_series(q_t: np.ndarray, q_f: np.ndarray, r_t: np.ndarray, r_f: np.ndarray,
                 step_s: float | None = None, min_overlap: int = 30,
                 mode: str = "reference") -> ENFMatch | None:
    """Slide the query over the reference and report the best alignment with a p-value.

    Both series are resampled onto a common step, mean-removed and unit-normalised, then
    cross-correlated with a sliding-window normalisation.

    **The p-value is the subtle part, and the obvious version of it is worthless.** Counting
    the fraction of other lags that beat the peak always gives ~0, because the peak *is* the
    maximum of the set it is being compared against. A synthetic test caught this: an
    unrelated reference series scored r = 0.75 with "p = 0".

    The reason an unrelated series correlates that well at all is physical. Grid frequency is
    strongly autocorrelated — the grid's inertia is tens of seconds — so a ten-minute query
    holds only about ten *independent* samples, and the best of ten thousand trial alignments
    of two smooth random walks is a good-looking fit by chance.

    So the test is the same one the search verdict uses, which is built for exactly this: take
    the independent trial alignments (local maxima at least half a query apart), fit an
    exponential to the upper tail of the losers, and ask how unlikely the winner's **gap over
    the runner-up** is. A correlation peak that merely leads a crowd of equally good wrong
    alignments then gets p ≈ 1, which is the truth.
    """
    if len(q_t) < min_overlap or len(r_t) < min_overlap:
        return None
    step = step_s or float(np.median(np.diff(r_t))) or 1.0
    grid_q = np.arange(q_t[0], q_t[-1], step)
    grid_r = np.arange(r_t[0], r_t[-1], step)
    if len(grid_q) < min_overlap or len(grid_r) < len(grid_q) + 4:
        return None
    qi = np.interp(grid_q, q_t, q_f)
    ri = np.interp(grid_r, r_t, r_f)
    qi = qi - qi.mean()
    ri = ri - ri.mean()
    if qi.std() < 1e-12 or ri.std() < 1e-12:
        return None
    qn = qi / (np.linalg.norm(qi) + 1e-30)

    n = len(qi)
    lags = np.arange(0, len(ri) - n + 1)
    if len(lags) < 8:
        return None
    # sliding-window normalisation: each lag's reference segment is normalised on its own,
    # or long-term drift in the reference fakes a correlation peak wherever it is steepest
    cs = np.concatenate([[0.0], np.cumsum(ri)])
    cs2 = np.concatenate([[0.0], np.cumsum(ri * ri)])
    seg_sum = cs[lags + n] - cs[lags]
    seg_sq = cs2[lags + n] - cs2[lags]
    seg_var = np.maximum(seg_sq - seg_sum**2 / n, 1e-30)
    raw = np.array([float(np.dot(qn, ri[a:a + n])) for a in lags])
    corr = (raw - qn.sum() * seg_sum / n) / np.sqrt(seg_var)

    k = int(np.argmax(corr))
    r_peak = float(corr[k])
    # sub-step refinement of the lag by a parabola through the three samples at the peak
    delta = 0.0
    if 0 < k < len(corr) - 1:
        a, b, c = corr[k - 1], corr[k], corr[k + 1]
        den = a - 2 * b + c
        if den != 0:
            delta = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    p = _tail_p_value(corr, guard=max(n // 2, 1))
    # Query sample j sits at media time grid_q[j] = grid_q[0] + j*step and, at the winning
    # lag, aligns with reference time grid_r[0] + (lag + j)*step. Media time *zero* therefore
    # maps to the lag time minus grid_q[0] — which is q_t[0], half an analysis window in.
    offset = float(grid_r[0] + (lags[k] + delta) * step - grid_q[0])
    return ENFMatch(offset, r_peak, p, n, step, mode)


def _tail_p_value(corr: np.ndarray, guard: int, k_frac: float = 0.25,
                  k_min: int = 5, k_max: int = 40, max_picks: int = 300) -> float:
    """Chance that the best trial alignment would lead the runner-up by the observed gap.

    Independent trials are the local maxima of the correlation at least ``guard`` lags apart;
    neighbouring lags share nearly all their samples and are not separate attempts. The upper
    tail of the losing trials is taken as exponential, and the spacing between the two largest
    draws from such a tail is itself exponential with the same mean, giving
    ``p = exp(-gap / m)``. Identical reasoning to :mod:`aerolocate.verdict`, which is the
    point: the wrong alignments of this very recording are the only calibration available.
    """
    order = np.argsort(-corr)
    picked: list[int] = []
    for i in order:
        if all(abs(int(i) - j) >= guard for j in picked):
            picked.append(int(i))
        if len(picked) >= max_picks:
            break
    vals = corr[np.array(picked, int)]
    if len(vals) < 8:
        return float("nan")
    null = vals[1:]
    k = int(np.clip(round(k_frac * len(null)), k_min, k_max))
    if len(null) < k + 3:
        k = max(2, len(null) - 3)
    u = float(null[k])
    m = float(np.mean(null[:k] - u))
    gap = float(vals[0] - null[0])
    if m <= 0:
        return 0.0 if gap > 0 else 1.0
    return float(np.exp(-max(gap, 0.0) / m))


def load_reference(path: str | Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Reference series from CSV (``unix_time,frequency``) or an audio recording.

    An audio reference is extracted with the same code path as the query, which matters: a
    systematic bias in the extractor then cancels in the correlation instead of degrading it.
    """
    p = Path(path)
    if p.suffix.lower() in (".csv", ".tsv", ".txt"):
        import csv

        ts: list[float] = []
        fs: list[float] = []
        with open(p, newline="", encoding="utf-8") as fh:
            sniff = fh.read(4096)
            fh.seek(0)
            delim = "\t" if "\t" in sniff.splitlines()[0] else ","
            for row in csv.reader(fh, delimiter=delim):
                if len(row) < 2:
                    continue
                try:
                    ts.append(float(row[0]))
                    fs.append(float(row[1]))
                except ValueError:
                    continue            # a header line
        if len(ts) < 10:
            return None
        order = np.argsort(ts)
        return np.asarray(ts, float)[order], np.asarray(fs, float)[order]

    from ..media import load_audio

    x, sr = load_audio(p, sr=ENF_SR)
    nominal, _, _ = identify_nominal(x, sr)
    s = extract_from_audio(x, sr, nominal)
    t, f = s.detrended()
    return (t, f) if len(t) > 10 else None


# -------------------------------------------------------------------------------- the analyzer


class ENFAnalyzer:
    name = "enf"
    tier = 1
    pass_no = 1

    def applicable(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> str | None:
        if bundle.info.kind == "image":
            return "a single still frame carries no time-varying flicker to measure"
        if bundle.info.kind == "audio" or bundle.has_audio:
            if bundle.info.likely_silent_track:
                return (
                    f"the audio track is {bundle.info.audio_bitrate} bit/s, which indicates a "
                    "silent stream rather than real audio"
                )
            return None
        if bundle.info.kind == "video":
            return None            # video without audio can still yield flicker ENF
        return "no audio and no video frames"

    def run(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> list[Evidence]:
        reason = self.applicable(bundle, ctx, hints)
        if reason:
            return [skipped(self.name, reason, self.tier)]

        series: ENFSeries | None = None
        ident: dict = {}
        confidence_nominal = 0.0

        if bundle.has_audio:
            x, sr = bundle.audio(sr=ENF_SR)
            if len(x) < sr * 30:
                return [skipped(self.name, f"only {len(x) / sr:.0f} s of audio; ENF needs ~30 s+", self.tier)]
            nominal, confidence_nominal, ident = identify_nominal(x, sr)
            ctx.log(
                f"  ENF: nominal {nominal:.0f} Hz "
                f"(50 Hz harmonics {ident['total_50']:.1f} dB vs 60 Hz {ident['total_60']:.1f} dB)"
            )
            series = extract_from_audio(x, sr, nominal)
            if series.coverage < 0.1:
                ctx.log(f"  ENF: audio hum too weak ({series.coverage:.0%} of frames usable)")
                series = None

        if series is None and bundle.info.kind == "video":
            for nominal in (50.0, 60.0):
                cand = extract_from_video(bundle, nominal, ctx=ctx)
                if cand.coverage > 0.2:
                    series = cand
                    confidence_nominal = 0.3     # flicker alone barely distinguishes the two
                    break

        if series is None or series.coverage < 0.1:
            return [
                skipped(
                    self.name,
                    "no stable mains component found in audio or video "
                    "(no artificial lighting, or the hum was filtered out)",
                    self.tier,
                )
            ]

        out: list[Evidence] = []
        detail = {**series.summary_dict(), "nominal_identification": ident}
        if np.isfinite(series.disagreement_hz) and series.disagreement_hz > MAX_ESTIMATOR_DISAGREE_HZ:
            detail["warning"] = (
                f"the STFT and Hilbert estimators disagree by {series.disagreement_hz * 1000:.0f} mHz, "
                "well above the grid's own excursions — something else is in the band and this "
                "series should not be trusted for matching"
            )

        # --- mode 3, always available: the nominal frequency as a regional prior
        countries = mains_frequency_countries(series.nominal)
        out.append(_categorical(self.name, series, countries, confidence_nominal, detail))

        # --- modes 1 and 2: match against a reference to get a time
        ref = self._reference(bundle, ctx, hints, series)
        if ref is None:
            out.append(
                Evidence(
                    analyzer=self.name,
                    kind=EvidenceKind.NEGATIVE,
                    summary=(
                        "no ENF reference series available, so the recording could not be "
                        "timestamped — only the 50/60 Hz regional prior above"
                    ),
                    confidence=0.0,
                    weight=0.0,
                    detail={
                        "mode": "identify",
                        "how_to_fix": (
                            "pass --enf-ref with a CSV of unix_time,frequency or an audio "
                            "recording from a known grid and time. Open grid APIs cover "
                            "Great Britain (NESO), the Nordic grid (Fingrid) and Denmark "
                            "(Energi Data Service); North America has no free continuous "
                            "archive known to this project."
                        ),
                    },
                )
            )
            return out

        (r_t, r_f), mode, ref_label = ref
        q_t, q_f = series.detrended()
        m = match_series(q_t, q_f, r_t, r_f, mode=mode)
        if m is None:
            out.append(
                Evidence(
                    analyzer=self.name, kind=EvidenceKind.NEGATIVE,
                    summary="the ENF reference and the recording do not overlap enough to match",
                    confidence=0.0, weight=0.0,
                    detail={"mode": mode, "reference": ref_label, **detail},
                )
            )
            return out

        duration = float(q_t[-1] - q_t[0])
        # Two criteria, because they catch different failures and were measured to.
        #
        # `r` is the primary discriminator: the extractor tracks the series to ~2 mHz against
        # a signal that wanders ~20 mHz, so a genuine match comes in near 0.99 (measured
        # 0.993 across synthetic cases), while an unrelated reference caps around 0.70.
        #
        # `p` is the guard. Grid frequency is strongly autocorrelated, so a ten-minute query
        # holds only ~10 independent samples and the best of thousands of trial alignments
        # can look good by chance; p asks whether the winner's lead over the runner-up is
        # more than that crowd would produce. Measured: true matches 0.007-0.095, unrelated
        # references 0.15-0.50 — real separation, but not a wide margin, which is why both
        # criteria are required rather than either alone.
        good = m.r >= MIN_MATCH_R and np.isfinite(m.p) and m.p < MAX_MATCH_P
        win = m.window(duration)
        msg = (
            f"ENF matched {ref_label} at {_iso(m.offset_s)} UTC "
            f"(r = {m.r:.3f}, p = {m.p:.3g}, {m.n_overlap} samples at {m.resolution_s:g} s)"
        )
        if not good:
            msg += " — too weak to rely on"
        out.append(
            TimeEvidence(
                analyzer=self.name,
                kind=EvidenceKind.TIME if good else EvidenceKind.NEGATIVE,
                summary=msg,
                confidence=float(np.clip(1.0 - (m.p if np.isfinite(m.p) else 0.5), 0.0, 0.99)),
                weight=1.0 if good else 0.0,
                detail={
                    "mode": mode, "reference": ref_label, "offset_utc": m.offset_s,
                    "r": round(m.r, 4), "p": None if not np.isfinite(m.p) else round(m.p, 6),
                    **detail,
                },
                windows=[win] if good else [],
            )
        )
        if good:
            hints.media_t0_utc = m.offset_s
        return out

    # ----------------------------------------------------------------- reference resolution

    def _reference(self, bundle: MediaBundle, ctx: RunContext, hints: Hints, series: ENFSeries):
        """``((t, f), mode, label)`` or ``None``."""
        if hints.enf_ref:
            ref = load_reference(hints.enf_ref)
            if ref:
                return ref, "reference", f"the supplied reference {Path(hints.enf_ref).name}"
            ctx.log(f"  ENF: could not read the reference {hints.enf_ref}")

        if ctx.offline:
            return None
        window = hints.best_window
        if window is None:
            # Without any time hint there is nothing to query an API for: these archives are
            # indexed by date, and asking for "all of history" is neither polite nor possible.
            ctx.log(
                "  ENF: no candidate date, so no grid API can be queried. Supply --day or "
                "--enf-ref to enable timestamping."
            )
            return None
        from ..data import grid_freq

        for grid in grid_freq.grids_for_nominal(series.nominal):
            try:
                ref = grid_freq.fetch(grid, window.start - 7200, window.end + 7200, ctx)
            except Exception as exc:                               # noqa: BLE001
                ctx.log(f"  ENF: {grid.name} unavailable ({type(exc).__name__}: {exc})")
                continue
            if ref is not None and len(ref[0]) > 60:
                return ref, "grid-api", f"the {grid.label} frequency archive"
        return None


def _categorical(name: str, series: ENFSeries, countries: set[str], conf: float, detail: dict):
    from ..evidence import CategoricalEvidence

    return CategoricalEvidence(
        analyzer=name,
        kind=EvidenceKind.CATEGORICAL,
        summary=(
            f"mains hum locked at {series.nominal:.0f} Hz nominal "
            f"({series.coverage:.0%} of frames usable, σ {series.std_mhz:.0f} mHz, "
            f"via {series.source}) — consistent with {len(countries)} countries"
        ),
        confidence=max(conf, 0.3),
        detail={**detail, "countries": sorted(countries), "mode": "identify"},
        priors={c: 0.0 for c in countries},
    )


def _iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.UTC).strftime("%Y-%m-%d %H:%M:%S")


register(ENFAnalyzer())
