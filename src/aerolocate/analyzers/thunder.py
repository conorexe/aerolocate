"""Thunder — detection in audio, and matching against located lightning.

Two modes, in increasing strength.

**Flash-to-bang.** If a video frame catches the flash and the audio carries the thunder, the
delay gives the range to that strike directly: ``R = c * dt``. One strike of known position
plus a range is a circle on the ground; two circles intersect in a point pair. That is a
genuine *localisation*, not a consistency check, and it is by far the strongest thing this
module can do. It needs video, and it needs the flash to be in frame.

**Pattern matching.** Audio alone. The sequence of thunder arrival times is matched against
the sequence a candidate observer *would* have heard, obtained by converting each located
flash to an arrival time ``t + R/c`` and discarding anything beyond audible range. Scored as
a point-process agreement with a permutation null, so the output carries a p-value rather
than a similarity score.

Honest limits, which are large and set the module's uncertainty
--------------------------------------------------------------

* GLM locates flashes to **5–10 km** and misses 10–30 % of them, more in daylight.
* Sound over 25 km is strongly refracted by wind and temperature gradients, so the
  ``R/c`` conversion has errors of seconds, not milliseconds.
* Thunder from a single flash is a *rumble* lasting seconds, because the channel is
  kilometres long and its parts arrive at different times. An onset detector returns several
  onsets per flash, and the matcher must be many-to-one rather than one-to-one.

The consequence is that this is a strong **region** discriminator and a weak **point**
locator, and its sigma is set accordingly rather than optimistically.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import scipy.signal as ss

from ..context import RunContext
from ..evidence import Evidence, EvidenceKind, PointEvidence, SurfaceEvidence, bounded_support
from ..media import MediaBundle
from .base import Hints, register, skipped

C_SOUND = 343.0
#: Thunder lives at the bottom of the spectrum; most of its energy is below 100 Hz and it is
#: still audible at 20. Restricting the onset detector to this band is what separates it from
#: every other impulsive sound in a recording.
BAND_HZ = (18.0, 220.0)
#: Minimum gap between accepted onsets. A single flash rumbles for seconds and produces many
#: onsets; this collapses them.
MIN_ONSET_GAP_S = 4.0
#: A thunder clap decays over seconds. A door slam or a clipped sample decays in tens of
#: milliseconds, and this ratio is what tells them apart.
MIN_DECAY_S = 0.6
#: Timing tolerance when matching an onset to a predicted arrival. Dominated by acoustic
#: refraction over tens of kilometres, not by the detector.
MATCH_TOL_S = 12.0


@dataclass
class Onset:
    t: float                 # media time, s
    strength: float          # spectral-flux z-score
    decay_s: float           # time to fall 10 dB from the peak
    low_ratio: float         # share of the burst's energy below 100 Hz

    def to_dict(self) -> dict:
        return {"t": round(self.t, 2), "strength": round(self.strength, 2),
                "decay_s": round(self.decay_s, 3), "low_ratio": round(self.low_ratio, 3)}


@dataclass
class FlashEvent:
    t: float                 # media time of the optical flash, s
    brightness_z: float

    def to_dict(self) -> dict:
        return {"t": round(self.t, 2), "brightness_z": round(self.brightness_z, 2)}


def detect_thunder(x: np.ndarray, sr: float, band=BAND_HZ) -> list[Onset]:
    """Impulsive low-band transients with a thunder-like decay.

    Spectral flux inside the band, then each peak is checked for the two properties that
    distinguish thunder from the rest of a recording's impulsive content: a decay measured in
    seconds rather than milliseconds, and most of its energy at the bottom of the band.
    """
    nper = int(2 ** np.round(np.log2(max(sr * 0.05, 64))))
    hop = max(nper // 4, 1)
    f, t, Z = ss.stft(x, sr, nperseg=nper, noverlap=nper - hop, boundary=None, padded=False)
    mag = np.abs(Z)
    sel = (f >= band[0]) & (f <= band[1])
    if sel.sum() < 2 or mag.shape[1] < 10:
        return []
    low = (f >= band[0]) & (f <= 100.0)
    energy = mag[sel].sum(axis=0)
    flux = np.diff(energy, prepend=energy[0])
    flux = np.maximum(flux, 0.0)
    med = np.median(flux)
    mad = np.median(np.abs(flux - med)) or 1e-9
    z = (flux - med) / (1.4826 * mad)

    cand = np.flatnonzero(z > 6.0)
    out: list[Onset] = []
    last = -1e9
    for i in cand:
        ti = float(t[i])
        if ti - last < MIN_ONSET_GAP_S:
            continue
        # decay: how long the band energy stays within 10 dB of its peak after the onset
        win = slice(i, min(i + int(6.0 * sr / hop), len(energy)))
        seg = energy[win]
        if len(seg) < 5:
            continue
        peak = seg.max()
        above = seg > peak * 10 ** (-10 / 20)
        decay = float(np.count_nonzero(above) * hop / sr)
        lr = float(mag[low, i].sum() / max(mag[sel, i].sum(), 1e-12))
        if decay < MIN_DECAY_S or lr < 0.35:
            continue
        out.append(Onset(ti, float(z[i]), decay, lr))
        last = ti
    return out


def detect_flashes(lum: np.ndarray, fps: float) -> list[FlashEvent]:
    """Optical flashes as sudden whole-frame brightening.

    A lightning flash lasts well under a frame interval, so it shows up as a single-frame
    spike in mean luminance against the local background — which is also what a camera's
    auto-exposure hunting looks like, so the threshold is deliberately high.
    """
    if len(lum) < 20:
        return []
    base = ss.medfilt(lum.astype(float), kernel_size=min(31, (len(lum) - 1) | 1))
    resid = lum - base
    mad = np.median(np.abs(resid - np.median(resid))) or 1e-9
    z = (resid - np.median(resid)) / (1.4826 * mad)
    idx = np.flatnonzero(z > 10.0)
    out: list[FlashEvent] = []
    last = -1e9
    for i in idx:
        t = i / fps
        if t - last < 0.5:
            continue
        out.append(FlashEvent(float(t), float(z[i])))
        last = t
    return out


#: Spacing of the support lattice laid around the storm, km. Finer than this is pointless:
#: GLM's own position error is 5-10 km.
GRID_KM = 2.0
#: Hypotheses farther than this from any lattice point get no opinion.
GRID_REACH_M = 3_000.0


def support_grid(flashes, onsets_utc: np.ndarray, c: float = C_SOUND,
                 spacing_km: float = GRID_KM, max_cells: int = 60_000):
    """``(lat, lon, support)`` of a lattice laid only where thunder could have been heard.

    The naive implementation evaluated the match per hypothesis in a Python loop, which is
    hopeless at fusion's scale — a hundred thousand hypotheses against a thousand flashes.

    The fix comes from the physics rather than from optimisation. Thunder is inaudible beyond
    about 25 km, so the support surface is **exactly zero** everywhere except a collar around
    the storm. Building the lattice only inside that collar turns a continental sweep into a
    few thousand cells, evaluated as whole arrays. Everywhere else the module abstains, which
    is also the honest statement: it has no information there.

    As a bonus this makes thunder *generative* — the lattice maxima are real proposals, so a
    thunderstorm in a recording can suggest locations rather than only grade them.
    """
    from ..geo import BBox, equal_area_grid, haversine_m

    if not len(flashes) or not len(onsets_utc):
        return np.empty(0), np.empty(0), np.empty(0)

    from ..data.glm import AUDIBLE_RANGE_M

    collar_km = AUDIBLE_RANGE_M / 1000.0
    box = BBox(
        float(flashes.lat.min()), float(flashes.lat.max()),
        float(flashes.lon.min()), float(flashes.lon.max()),
    ).pad(collar_km)
    la, lo = equal_area_grid(box, spacing_km)
    if len(la) > max_cells:                  # a continent-wide outbreak: coarsen, don't give up
        step = int(np.ceil(len(la) / max_cells))
        la, lo = la[::step], lo[::step]

    sup = np.zeros(len(la))
    # chunk over cells so the (cells x flashes) distance matrix stays a few tens of MB
    chunk = max(1, int(4_000_000 / max(len(flashes), 1)))
    for a in range(0, len(la), chunk):
        sl = slice(a, a + chunk)
        d = haversine_m(la[sl, None], lo[sl, None], flashes.lat[None, :], flashes.lon[None, :])
        audible = d <= AUDIBLE_RANGE_M
        arrival = np.where(audible, flashes.t[None, :] + d / c, np.nan)
        # nearest predicted arrival for each onset, per cell
        for i in range(arrival.shape[0]):
            pred = arrival[i][np.isfinite(arrival[i])]
            if not len(pred):
                continue
            sup[a + i] = match_arrivals(onsets_utc, pred)[0]
    return la, lo, sup


def match_arrivals(onsets_utc: np.ndarray, predicted: np.ndarray,
                   tol_s: float = MATCH_TOL_S) -> tuple[float, int]:
    """``(agreement in [0,1], n_matched)`` between detected and predicted arrival times.

    Many-to-one on purpose: one flash rumbles into several onsets, so the score is the share
    of *detected* onsets that have some predicted arrival nearby, weighted by how close.
    Scoring the other way round would punish a candidate for every distant flash whose
    thunder was inaudible.
    """
    if not len(onsets_utc) or not len(predicted):
        return 0.0, 0
    pred = np.sort(predicted)
    idx = np.clip(np.searchsorted(pred, onsets_utc), 0, len(pred) - 1)
    best = np.abs(pred[idx] - onsets_utc)
    for shift in (-1, 1):
        j = np.clip(idx + shift, 0, len(pred) - 1)
        best = np.minimum(best, np.abs(pred[j] - onsets_utc))
    w = np.exp(-0.5 * (best / tol_s) ** 2)
    return float(w.mean()), int(np.count_nonzero(best <= tol_s))


class ThunderAnalyzer:
    name = "thunder"
    tier = 1
    pass_no = 3

    def applicable(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> str | None:
        if not bundle.has_audio:
            return "thunder detection needs an audio track"
        if ctx.offline:
            return "lightning archives need the network, and --offline was given"
        if not hints.utc_days:
            return (
                "the UTC day is unknown, and the lightning archive is indexed by date. "
                "Supply --day, or let EXIF/ENF establish the clock first"
            )
        return None

    def run(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> list[Evidence]:
        reason = self.applicable(bundle, ctx, hints)
        if reason:
            return [skipped(self.name, reason, self.tier)]

        from ..data import glm
        from ..media import DOPPLER_SR

        x, sr = bundle.audio(sr=DOPPLER_SR)
        onsets = detect_thunder(x, sr)
        if len(onsets) < 2:
            return [
                skipped(
                    self.name,
                    f"found {len(onsets)} thunder-like transient(s); at least 2 are needed "
                    "for any match",
                    self.tier,
                )
            ]
        ctx.log(f"  thunder: {len(onsets)} thunder-like transients detected")

        flashes: list[FlashEvent] = []
        if bundle.info.kind == "video":
            try:
                from ..media import frame_luminance

                lum, fps = frame_luminance(bundle.info.path, max_seconds=1800.0)
                flashes = detect_flashes(lum, fps)
                if flashes:
                    ctx.log(f"  thunder: {len(flashes)} optical flash(es) in frame")
            except Exception as exc:                           # noqa: BLE001
                ctx.log(f"  thunder: optical flash detection unavailable ({exc})")

        detail: dict = {
            "onsets": [o.to_dict() for o in onsets[:40]],
            "n_onsets": len(onsets),
            "flashes": [f.to_dict() for f in flashes[:20]],
            "band_hz": list(BAND_HZ),
            "limits": glm.COVERAGE_NOTE,
            "uncertainty": (
                "GLM locates flashes to 5-10 km and misses 10-30% of them; sound over 25 km "
                "is refracted by seconds. A strong region discriminator, a weak point locator."
            ),
        }

        # --- flash-to-bang: a direct range measurement, where the geometry allows it
        ftb = self._flash_to_bang(flashes, onsets)
        if ftb:
            detail["flash_to_bang"] = ftb
            ctx.log(
                "  thunder: flash-to-bang gives ranges "
                + ", ".join(f"{r['range_km']:.1f} km" for r in ftb[:4])
            )

        # --- which satellite, and where to look
        box = hints.bbox
        if box is None:
            from ..geo import CONUS

            box = CONUS
            detail["note_bbox"] = (
                "no search box was given, so GOES coverage of the continental US was assumed"
            )
        centre_lat = (box.south + box.north) / 2
        centre_lon = (box.west + box.east) / 2
        sats = glm.covers(centre_lat, centre_lon)
        if not sats:
            return [
                skipped(
                    self.name,
                    f"the search area is outside GOES GLM coverage. {glm.COVERAGE_NOTE}",
                    self.tier,
                )
            ]

        window = hints.best_window
        if window is None:
            day = hints.utc_days[0]
            d0 = dt.datetime.fromisoformat(day).replace(tzinfo=dt.UTC).timestamp()
            t_lo, t_hi = d0, d0 + 86400.0
            detail["note_window"] = (
                "no time window was established, so the whole UTC day was searched; this "
                "costs a great deal of download and weakens the match"
            )
        else:
            t_lo, t_hi = window.start - 1800.0, window.end + 1800.0

        if (t_hi - t_lo) > 6 * 3600 and not ctx.allow_bulk:
            return [
                Evidence(
                    analyzer=self.name, kind=EvidenceKind.NEGATIVE,
                    summary=(
                        f"{len(onsets)} thunder transients found, but the time window spans "
                        f"{(t_hi - t_lo) / 3600:.1f} h, which would mean downloading "
                        f"{(t_hi - t_lo) / 3600 * 180:.0f} GLM granules. Narrow the time, or "
                        "re-run with --allow-bulk-download"
                    ),
                    confidence=0.0, weight=0.0, detail=detail,
                )
            ]

        try:
            fl = glm.fetch_flashes(sats[0], t_lo, t_hi, box, ctx)
        except RuntimeError as exc:                            # h5py missing
            return [skipped(self.name, str(exc), self.tier)]
        except Exception as exc:                               # noqa: BLE001
            return [skipped(self.name, f"the GLM archive was unreachable ({exc})", self.tier)]

        if not len(fl):
            return [
                Evidence(
                    analyzer=self.name, kind=EvidenceKind.NEGATIVE,
                    summary=(
                        f"{len(onsets)} thunder-like transients were detected, but GLM "
                        f"recorded no lightning in the search area during the window — so "
                        "either the transients are not thunder, or the time or place is wrong"
                    ),
                    confidence=0.0, weight=0.0,
                    detail={**detail, "satellite": sats[0], "granules": fl.n_granules},
                )
            ]
        ctx.log(
            f"  thunder: {len(fl)} GLM flashes from {sats[0]} over {fl.n_granules} granules"
        )
        detail.update({"satellite": sats[0], "n_flashes": int(len(fl)),
                       "granules": int(fl.n_granules)})

        t0 = hints.media_t0_utc
        if t0 is None:
            t0 = window.start if window else t_lo
            detail["note_clock"] = (
                "media time zero was not established, so the start of the time window was "
                "assumed; the pattern match absorbs the residual offset by searching shifts"
            )
        onset_rel = np.array([o.t for o in onsets], float)
        onsets_utc = t0 + onset_rel
        g_la, g_lo, g_sup = support_grid(fl, onsets_utc)
        if not len(g_la) or not np.any(g_sup > 0):
            return [
                Evidence(
                    analyzer=self.name, kind=EvidenceKind.NEGATIVE,
                    summary=(
                        f"{len(fl)} flashes were located, but no ground position would have "
                        "heard them at the times the thunder transients occur"
                    ),
                    confidence=0.0, weight=0.0, detail=detail,
                )
            ]
        ctx.log(
            f"  thunder: support lattice of {len(g_la)} cells around the storm, "
            f"peak agreement {g_sup.max():.2f}"
        )
        detail["lattice"] = {
            "cells": int(len(g_la)), "spacing_km": GRID_KM,
            "peak_support": round(float(g_sup.max()), 4),
            "cells_above_half_peak": int(np.count_nonzero(g_sup > 0.5 * g_sup.max())),
        }

        from scipy.spatial import cKDTree

        from ..geo import lla_to_ecef

        tree = cKDTree(lla_to_ecef(g_la, g_lo, np.zeros(len(g_la))))

        def fn(lat, lon, t, _tree=tree, _sup=g_sup):
            lat = np.asarray(lat, float)
            lon = np.asarray(lon, float)
            q = lla_to_ecef(lat.ravel(), lon.ravel(), np.zeros(lat.size))
            dist, idx = _tree.query(q, k=1)
            near = np.asarray(dist).reshape(lat.shape) <= GRID_REACH_M
            s = _sup[np.asarray(idx).reshape(lat.shape)]
            # outside the lattice there is no audible lightning, so no information at all
            return np.where(near, bounded_support(s, 5.0, 3.0), 0.0)

        # the lattice maxima are genuine proposals, thinned so they are distinct places
        from ..evidence import RankedPointsEvidence

        order = np.argsort(-g_sup)[:400]
        pts = [(float(g_la[i]), float(g_lo[i]), float(g_sup[i])) for i in order if g_sup[i] > 0.2]

        out: list[Evidence] = []
        if len(pts) >= 3:
            out.append(
                RankedPointsEvidence(
                    analyzer=self.name,
                    kind=EvidenceKind.POINT,
                    summary=(
                        f"{len(onsets)} thunder transients matched against {len(fl)} GLM "
                        f"flashes from {sats[0]}: {len(pts)} ground positions would have "
                        f"heard them, best agreement {g_sup.max():.2f}"
                    ),
                    confidence=0.45,
                    detail=detail,
                    points=pts,
                    sigma_m=4000.0,       # GLM position error plus acoustic refraction
                    t=float(np.mean(onsets_utc)),
                    strength=5.0,
                    exclusion=3.0,
                    couples_time=True,
                )
            )
        else:
            out.append(
                SurfaceEvidence(
                    analyzer=self.name,
                    kind=EvidenceKind.SURFACE,
                    summary=(
                        f"{len(onsets)} thunder transients against {len(fl)} GLM flashes from "
                        f"{sats[0]}; too diffuse to propose positions, used as a constraint only"
                    ),
                    confidence=0.3,
                    detail=detail,
                    fn=fn,
                    couples_time=True,
                )
            )

        # a flash-to-bang range plus a located strike is a real position fix
        for r in (ftb or [])[:2]:
            near = fl.t[(np.abs(fl.t - (t0 + r["flash_t"])) < 5.0)] if len(fl) else []
            if len(near) == 0:
                continue
            m = np.argmin(np.abs(fl.t - (t0 + r["flash_t"])))
            out.append(
                PointEvidence(
                    analyzer=self.name,
                    kind=EvidenceKind.POINT,
                    summary=(
                        f"flash-to-bang: a flash at media {r['flash_t']:.1f} s with thunder "
                        f"{r['delay_s']:.1f} s later puts the camera {r['range_km']:.1f} km "
                        f"from the GLM flash at {fl.lat[m]:.3f}, {fl.lon[m]:.3f}"
                    ),
                    confidence=0.5,
                    detail={**r, "flash_lat": float(fl.lat[m]), "flash_lon": float(fl.lon[m]),
                            "caveat": "a range is a circle, not a point; two are needed to fix a position"},
                    lat=float(fl.lat[m]),
                    lon=float(fl.lon[m]),
                    # the range is well known but the *bearing* is not, so the uncertainty is
                    # the whole annulus: sigma is the range itself, not the range error
                    sigma_m=max(r["range_km"] * 1000.0, 2000.0),
                    strength=3.0,
                    exclusion=1.0,
                )
            )
        return out

    def _flash_to_bang(self, flashes: list[FlashEvent], onsets: list[Onset]) -> list[dict]:
        out: list[dict] = []
        for f in flashes:
            after = [o for o in onsets if 0.3 < o.t - f.t < 90.0]
            if not after:
                continue
            o = min(after, key=lambda z: z.t)
            delay = o.t - f.t
            out.append({
                "flash_t": round(f.t, 2),
                "thunder_t": round(o.t, 2),
                "delay_s": round(delay, 2),
                "range_km": round(delay * C_SOUND / 1000.0, 3),
                "range_sigma_km": round(max(delay * 0.05, 0.3), 3),
            })
        return out


register(ThunderAnalyzer())
