"""Propeller-aircraft Doppler curves matched against historical ADS-B — the core module.

This is an **adapter over `dopplertrack`**, not a reimplementation. That package (MIT, on
PyPI) is the validated continental-scale pipeline: on the Oyster Bay challenge recording it
ranked the true flight pair 1st of 9,669 and placed the camera 32 m from truth with no region
given. Reimplementing it would be strictly worse code with none of the validation. See
DECISIONS.md D1 for what the pinned release does *not* include and how that is handled.

What AeroLocate adds around it
------------------------------

1. **Time is an unknown.** `dopplertrack` takes the UTC day as an input. Here it comes from
   whatever established a clock — EXIF, an ENF match, a livestream start time, or the user.
   **With no time evidence the module declines and says why**, because a continental search
   costs roughly 4 GB of download per candidate day and guessing days is not acceptable
   behaviour for a tool to decide on its own.
2. **A second detector.** `dopplertrack`'s grid-search-plus-Nelder–Mead detector is the
   default; `flyover.detect_matched` (a portable reimplementation of `doppler-locate`'s
   log-frequency matched filter) is available as a cross-check. They fail differently.
3. **Geometric source classification and a residual-based confidence**, from
   `doppler-locate`: a truck at 30 m produces a textbook Doppler sweep, and only the fitted
   distance and speed tell it from an aeroplane.
4. **The broadband-burst flag**, ported from `dopplertrack` ``main``.
5. **Evidence and fusion integration**: ranked candidates become proposals, and the module
   can also score an arbitrary point — which is the cheapest possible check on media whose
   answer is already suspected.

Event selection is the part that most affects the outcome
---------------------------------------------------------

The search needs **two** events, and which two matters more than almost anything else
downstream. Both references are explicit that two high, nearly-overhead passes leave a
plateau kilometres wide and a continent full of flight pairs that fit, whereas one low pass
to the side localises sharply. So events are ranked for *geometric usefulness* — close,
confidently fitted, not coincident with a broadband burst, and well separated in time — not
simply by how bright they are.
"""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass

import numpy as np

from ..cache import key_for
from ..context import OfflineError, RunContext
from ..evidence import Evidence, EvidenceKind, RankedPointsEvidence
from ..geo import CONUS, BBox
from ..media import DOPPLER_SR, MediaBundle
from ..verdict import verdict as compute_verdict
from .base import Hints, register, skipped
from .flyover import Detection, burst_fraction, burst_mask, classify, confidence

#: Band searched for the propeller blade-pass fundamental. Both references use roughly this;
#: below 60 Hz the band is full of mains hum and wind, above 300 Hz atmospheric absorption
#: takes a tone out over the kilometres that matter.
F_LO = 60.0
F_HI = 300.0
#: Minimum separation between the two events used for the search, seconds. Two passes a
#: minute apart are nearly the same geometry and the join gains almost nothing.
MIN_EVENT_SEP_S = 120.0
#: A detected event whose window is more than this fraction broadband burst is probably a
#: vehicle passing the microphone, whose engine tone sweeps exactly like an aircraft's.
#:
#: The value follows from how the fraction is measured rather than from taste: it is the
#: share of the +-90 s window around the CPA that is bursty, and a passing vehicle is loud
#: for tens of seconds, so a genuine contamination lands around 0.2-0.35. A threshold of
#: 0.35 would sit at the very top of that range and almost never fire.
MAX_BURST = 0.2
#: Approximate size of one UTC day of adsb.lol history, streamed. Quoted to the user before
#: anything is downloaded.
ADSB_DAY_GB = 4.0


@dataclass
class DopplerConfig:
    f_lo: float = F_LO
    f_hi: float = F_HI
    #: Harmonics used when *scoring* a modelled curve. Upstream's Oyster Bay run used 2 for
    #: the first event and 1 for the second.
    harmonics: int = 2
    #: Harmonics used when *detecting*. One, which is `dopplertrack`'s own default: the
    #: coarse grid search costs a factor per harmonic, and a second harmonic roughly doubles
    #: a stage that already dominates the module's run time.
    detect_harmonics: int = 1
    top_events: int = 8
    detector: str = "dopplertrack"       # "dopplertrack" | "matched" | "both"
    score_mode: str = "brightness"       # or "ridge", for a faint curve
    spacing_m: float = 200.0
    coarse_m: float = 1000.0
    v_tol: float = 0.35
    d_tol: tuple[float, float] = (0.4, 2.5)
    use_dem: bool = True
    refine: bool = True


def rank_events(dets: list[Detection]) -> list[Detection]:
    """Order detections by how useful they are for *locating*, not by brightness.

    The score rewards a confident fit, penalises a pass that was nearly overhead (a plateau
    kilometres wide), penalises one so far away that the curve is almost flat, and rejects
    anything coincident with a broadband burst. See the module docstring.
    """
    def usefulness(d: Detection) -> float:
        if d.kind != "aircraft":
            return -1e9
        conf = {"high": 2.0, "medium": 1.0, "low": 0.0}[d.confidence]
        # tau = d/v sets how fast the sweep happens; a few tens of seconds is ideal
        tau = d.tau
        shape = -abs(np.log(np.clip(tau, 1.0, 400.0) / 25.0))
        burst_pen = -6.0 if d.burst > MAX_BURST else 0.0
        return 2.0 * conf + shape + 0.05 * min(d.z, 40.0) + burst_pen

    return sorted(dets, key=lambda d: -usefulness(d))


def choose_pair(dets: list[Detection], min_sep_s: float = MIN_EVENT_SEP_S
                ) -> tuple[Detection, Detection, list[Detection]] | None:
    """The best two usable events plus any further ones, for `--extra`-style rescoring."""
    ranked = [d for d in rank_events(dets) if d.kind == "aircraft" and d.burst <= MAX_BURST]
    if len(ranked) < 2:
        return None
    first = ranked[0]
    for cand in ranked[1:]:
        if abs(cand.t_cpa - first.t_cpa) >= min_sep_s:
            rest = [d for d in ranked[1:] if d is not cand
                    and abs(d.t_cpa - first.t_cpa) >= 30 and abs(d.t_cpa - cand.t_cpa) >= 30]
            a, b = sorted((first, cand), key=lambda d: d.t_cpa)
            return a, b, rest
    return None


def _to_event_fit(d: Detection, c: float):
    """A `dopplertrack` ``EventFit`` from one of our detections."""
    from dopplertrack.tracks import EventFit

    half = max(1.5 * d.tau, 45.0)
    return EventFit(
        t_cpa=d.t_cpa,
        t_cpa_emit=d.t_cpa - d.d / c,
        f0=d.f0,
        v=d.v,
        d=d.d,
        t_start=d.t_cpa - half,
        t_end=d.t_cpa + half,
        score=d.z,
        f_pre=d.f0 * c / (c - d.v),
        f_post=d.f0 * c / (c + d.v),
    )


def _from_event_fit(ef, z: float = 0.0, detector: str = "dopplertrack") -> Detection:
    d = Detection(
        t_cpa=float(ef.t_cpa), f0=float(ef.f0), v=float(ef.v), d=float(ef.d),
        z=float(getattr(ef, "score", z)), refined=True, detector=detector,
    )
    d.kind = classify(d)
    return d


class DopplerAnalyzer:
    name = "doppler"
    tier = 1
    pass_no = 3

    def __init__(self, config: DopplerConfig | None = None):
        self.config = config or DopplerConfig()

    # ------------------------------------------------------------------- applicability

    def applicable(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> str | None:
        if not bundle.has_audio:
            return "the Doppler method needs an audio track"
        if bundle.info.likely_silent_track:
            return (
                f"the audio track is {bundle.info.audio_bitrate} bit/s, which indicates a "
                "silent stream (archived webcams frequently carry one)"
            )
        dur = bundle.info.duration_s or 0.0
        if dur and dur < 240:
            return (
                f"only {dur:.0f} s of audio; the method needs two flyovers at least "
                f"{MIN_EVENT_SEP_S:.0f} s apart, so roughly 5 minutes is the floor"
            )
        # Check this *here*, not after detection. Flyover detection is the most expensive
        # stage in the whole tool — minutes of grid search and curve fitting — and running it
        # before discovering that no search is possible wastes all of it. Use
        # `aerolocate detect` to find flyovers without a search.
        return self._day_gate(ctx, hints)

    # --------------------------------------------------------------------------- run

    def run(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> list[Evidence]:
        reason = self.applicable(bundle, ctx, hints)
        if reason:
            return [skipped(self.name, reason, self.tier)]

        cfg = self.config
        from dopplertrack.audio import Spectrogram, compute_spectrogram
        from dopplertrack.doppler import speed_of_sound

        c = speed_of_sound()

        # --- spectrogram (cached: an hour of audio is ~30 s of STFT)
        spec_key = f"{bundle.info.digest}-{key_for('spec', cfg.f_lo, cfg.f_hi)}.npz"
        spec_path = ctx.cache.path("media", spec_key)
        if spec_path.exists():
            sp = Spectrogram.load(spec_path)
            ctx.log(f"  doppler: reusing cached spectrogram {sp.S.shape}")
        else:
            x, sr = bundle.audio(sr=DOPPLER_SR)
            ctx.log(f"  doppler: {len(x) / sr / 60:.1f} min of audio at {sr} Hz")
            sp = compute_spectrogram(x, sr, nperseg=8192, hop_s=0.25, fmin=40.0, fmax=450.0,
                                     whiten_window_s=600.0)
            with ctx.cache.writing("media", spec_key) as tmp:
                sp.save(tmp)
            ctx.log(f"  doppler: whitened spectrogram {sp.S.shape}")

        # --- detection
        dets = self._detect(sp, ctx, c)
        if not dets:
            return [
                skipped(
                    self.name,
                    "no aircraft Doppler curves found in the recording "
                    f"(searched {cfg.f_lo:.0f}-{cfg.f_hi:.0f} Hz)",
                    self.tier,
                )
            ]
        aircraft = [d for d in dets if d.kind == "aircraft"]
        close = [d for d in dets if d.kind != "aircraft"]
        ctx.log(
            f"  doppler: {len(aircraft)} aircraft-like curves, {len(close)} close/slow "
            f"sources set aside"
        )

        det_detail = {
            "detections": [d.to_dict() for d in dets],
            "n_aircraft": len(aircraft),
            "n_close_sources": len(close),
            "band_hz": [cfg.f_lo, cfg.f_hi],
            "detector": cfg.detector,
            "confidence_rule": (
                "a straight-line flyby fit must follow the traced ridge to within 1.0% of "
                "its frequency (high: 0.6%). Calibrated upstream on one recording, so these "
                "grades are optimistic."
            ),
            "classification_rule": (
                f"a source is 'aircraft' only at >= {150:.0f} m and >= {30:.0f} m/s; road "
                "vehicles and machinery make the same curves at close range and low speed"
            ),
        }

        pair = choose_pair(aircraft)
        if pair is None:
            return [
                Evidence(
                    analyzer=self.name,
                    kind=EvidenceKind.NEGATIVE,
                    summary=(
                        f"found {len(aircraft)} aircraft curve(s) but not two usable events "
                        f"at least {MIN_EVENT_SEP_S:.0f} s apart, so no search is possible"
                    ),
                    confidence=0.0,
                    weight=0.0,
                    detail=det_detail,
                )
            ]
        ev1, ev2, extra = pair
        dt_heard = ev2.t_cpa - ev1.t_cpa
        ctx.log(
            f"  doppler: events at {ev1.t_cpa:.0f} s (f0 {ev1.f0:.1f} Hz, {ev1.v:.0f} m/s, "
            f"{ev1.d / 1000:.1f} km) and {ev2.t_cpa:.0f} s "
            f"(f0 {ev2.f0:.1f} Hz, {ev2.v:.0f} m/s, {ev2.d / 1000:.1f} km), "
            f"{dt_heard:.0f} s apart"
        )

        # --- the day index: the gate that most often stops this module
        gate = self._day_gate(ctx, hints)
        if gate:
            return [
                Evidence(
                    analyzer=self.name,
                    kind=EvidenceKind.NEGATIVE,
                    summary=f"two usable flyovers were found, but no search was run: {gate}",
                    confidence=0.0,
                    weight=0.0,
                    detail={**det_detail, "events": [ev1.to_dict(), ev2.to_dict()],
                            "dt_heard_s": dt_heard, "blocked_by": gate},
                )
            ]

        box = hints.bbox or self._box_from_regions(hints) or CONUS
        results = []
        for day in hints.utc_days[:2]:
            try:
                res = self._search(sp, ev1, ev2, extra, day, box, ctx, c, det_detail)
            except OfflineError as exc:
                return [skipped(self.name, str(exc), self.tier)]
            except Exception as exc:                           # noqa: BLE001
                ctx.log(f"  doppler: search failed for {day}: {type(exc).__name__}: {exc}")
                continue
            if res is not None:
                results.append(res)
        if not results:
            return [
                Evidence(
                    analyzer=self.name, kind=EvidenceKind.NEGATIVE,
                    summary="the ADS-B search produced no candidates for any candidate day",
                    confidence=0.0, weight=0.0,
                    detail={**det_detail, "days_tried": hints.utc_days[:2]},
                )
            ]
        results.sort(key=lambda r: -r["best_score"])
        return [results[0]["evidence"]] + [r["evidence"] for r in results[1:]]

    # --------------------------------------------------------------------- internals

    def _detect(self, sp, ctx: RunContext, c: float) -> list[Detection]:
        cfg = self.config
        out: list[Detection] = []
        if cfg.detector in ("dopplertrack", "both"):
            from dopplertrack.tracks import detect_events

            ctx.log("  doppler: detecting with dopplertrack (grid search + Nelder-Mead)")
            fits = detect_events(
                sp, cfg.f_lo, cfg.f_hi, c=c, harmonics=cfg.detect_harmonics,
                top=cfg.top_events, workers=ctx.workers,
            )
            mask = burst_mask(sp)
            for ef in fits:
                d = _from_event_fit(ef)
                d.burst = burst_fraction(mask, sp.t, d.t_cpa)
                # the fit residual the confidence rule needs is not part of EventFit
                from .flyover import _ridge_residual

                d.rms_hz, d.points = _ridge_residual(sp, ef, c)
                d.confidence = confidence(d)
                out.append(d)
        if cfg.detector in ("matched", "both"):
            from .flyover import detect_matched

            ctx.log("  doppler: detecting with the log-frequency matched filter")
            out.extend(detect_matched(sp, cfg.f_lo * 0.8, min(cfg.f_hi * 2.0, 440.0),
                                      c=c, log=ctx.log))
        if cfg.detector == "both":
            from .flyover import merge_components

            out = merge_components(out)
        out.sort(key=lambda d: -d.z)
        return out

    def _day_gate(self, ctx: RunContext, hints: Hints) -> str | None:
        """Why the search cannot run, or ``None``."""
        if not hints.utc_days:
            return (
                "the UTC day is unknown. The Doppler search needs one day of ADS-B history, "
                "so supply --day YYYY-MM-DD, or let EXIF/ENF establish the clock first. "
                "Guessing days is not reasonable: each one costs roughly "
                f"{ADSB_DAY_GB:.0f} GB to stream"
            )
        earliest = min(hints.utc_days)
        if earliest < "2023-01-01":
            return (
                f"the recording appears to be from {earliest}, but free adsb.lol history "
                "starts in 2023. There is no free ADS-B source for earlier media"
            )
        if ctx.offline:
            return "the ADS-B day index is not cached and --offline was given"
        return None

    def _box_from_regions(self, hints: Hints) -> BBox | None:
        """Turn a strong regional prior into a search box, when it is tight enough to help."""
        from ..regions import country_boxes

        if not hints.regions:
            return None
        best = max(hints.regions.values())
        codes = [c for c, v in hints.regions.items() if v >= best - 0.5]
        if not codes or len(codes) > 6:
            return None
        boxes = [b for c in codes for b in country_boxes().get(c.upper(), [])]
        if not boxes:
            return None
        s = min(b[0] for b in boxes)
        n = max(b[1] for b in boxes)
        w = min(b[2] for b in boxes)
        e = max(b[3] for b in boxes)
        return BBox(s, n, w, e)

    def _day_index(self, day: str, box: BBox, ctx: RunContext):
        from dopplertrack.pipeline import fetch
        from dopplertrack.search import DayIndex

        name = f"{day}-{key_for('day', box.as_tuple())}.npz"
        path = ctx.cache.path("adsb", name)
        if path.exists():
            ctx.log(f"  doppler: reusing cached ADS-B index for {day}")
            return DayIndex.load(path)
        if not ctx.allow_bulk:
            raise OfflineError(
                f"the ADS-B index for {day} is not cached. Building it streams about "
                f"{ADSB_DAY_GB:.0f} GB from adsb.lol (nothing is stored beyond the "
                f"~200 MB index). Re-run with --allow-bulk-download to permit it"
            )
        ctx.allow_network(
            "adsb.lol globe_history",
            f"the UTC date {day} and the bounding box {box.as_tuple()} — no media, and no "
            "indication of where inside the box you are searching",
        )
        ctx.log(
            f"  doppler: streaming {ADSB_DAY_GB:.0f} GB of adsb.lol history for {day} "
            f"over {box.area_km2():,.0f} km2 (one-off; the index is cached)"
        )
        with ctx.cache.writing("adsb", name) as tmp:
            # `pipeline.fetch` has no log hook; it prints its own progress to stdout.
            idx = fetch(day, tmp, bbox=box.as_tuple(), prop_only=True, workers=ctx.workers)
        return idx

    def _search(self, sp, ev1: Detection, ev2: Detection, extra: list[Detection],
                day: str, box: BBox, ctx: RunContext, c: float, det_detail: dict):
        from dopplertrack.search import run_search

        idx = self._day_index(day, box, ctx)
        cfg = self.config
        elevation = None
        if cfg.use_dem and not ctx.offline:
            from dopplertrack.terrain import Terrain

            ctx.allow_network(
                "AWS Terrain Tiles",
                "the map-tile indices covering the search area — a coarse indication of "
                "where you are searching",
            )
            elevation = Terrain(zoom=12, cache_dir=str(ctx.cache.dir("dem"))).elevation

        f1 = _to_event_fit(ev1, c)
        f2 = _to_event_fit(ev2, c)
        cand_cache = str(ctx.cache.path("adsb", f"cands-{day}-{key_for(ev1.to_dict(), ev2.to_dict(), box.as_tuple())}.npz"))
        ctx.log(f"  doppler: searching {day} over {box.as_tuple()}")
        res = run_search(
            sp, f1, f2, idx,
            harmonics=(min(cfg.harmonics, 2), 1),
            v_tol=cfg.v_tol, d_tol=cfg.d_tol,
            spacing_m=cfg.spacing_m, coarse_m=cfg.coarse_m,
            elevation=elevation, c=c, score_mode=cfg.score_mode,
            workers=ctx.workers, cand_cache=cand_cache,
            bbox=(box.south, box.north, box.west, box.east),
            log=ctx.log,
        )
        if res is None or not len(res):
            return None

        if extra and cfg.refine:
            try:
                from dopplertrack.search import rescore_with_extra

                ex = [_to_event_fit(d, c) for d in extra[:3]]
                ctx.log(f"  doppler: rescoring the best pairs with {len(ex)} further flyover(s)")
                res = rescore_with_extra(sp, f1, ex, idx, res, log=ctx.log)
            except Exception as exc:                           # noqa: BLE001
                ctx.log(f"  doppler: --extra rescoring skipped ({type(exc).__name__}: {exc})")

        from dopplertrack.pipeline import best_per_pair

        per_pair = best_per_pair(res)
        vd = compute_verdict(
            per_pair["lat"].to_numpy(), per_pair["lon"].to_numpy(),
            per_pair["score"].to_numpy(), exclusion_km=5.0,
        )
        top = per_pair.head(60)
        points = [
            (float(r.lat), float(r.lon), float(r.score)) for r in top.itertuples()
        ]
        t_mid = _day_midpoint(day)
        best = points[0]
        summary = (
            f"{len(per_pair)} flight pairs scored for {day}; best point "
            f"{best[0]:.5f}, {best[1]:.5f} — {vd.verdict} (p = "
            f"{'n/a' if not np.isfinite(vd.p) else f'{vd.p:.2g}'})"
        )
        ev = RankedPointsEvidence(
            analyzer=self.name,
            kind=EvidenceKind.POINT,
            summary=summary,
            confidence=float(np.clip(1.0 - (vd.p if np.isfinite(vd.p) else 0.9), 0.0, 0.95)),
            detail={
                **det_detail,
                "day": day,
                "bbox": box.as_tuple(),
                "events": [ev1.to_dict(), ev2.to_dict()],
                "extra_events": [d.to_dict() for d in extra[:3]],
                "dt_heard_s": ev2.t_cpa - ev1.t_cpa,
                "n_pairs": int(len(per_pair)),
                "verdict": vd.to_dict(),
                "candidates": [
                    {"lat": round(p[0], 6), "lon": round(p[1], 6), "score": round(p[2], 4)}
                    for p in points[:20]
                ],
                "upstream": "dopplertrack.search.run_search",
            },
            points=points,
            sigma_m=max(cfg.spacing_m, 150.0),
            t=t_mid,
        )
        return {"evidence": ev, "best_score": best[2], "verdict": vd}


def _day_midpoint(day: str) -> float:
    d = dt.datetime.fromisoformat(day).replace(tzinfo=dt.UTC)
    return d.timestamp() + 43200.0


def point_score(bundle: MediaBundle, ctx: RunContext, hints: Hints, lat: float, lon: float,
                day: str) -> dict | None:
    """Score one known location — the cheapest check on media whose answer is suspected.

    `dopplertrack`'s ``--point`` path: the lens stage runs on a single point instead of a
    lattice, so this costs seconds once the day index exists rather than the tens of minutes
    a continental search takes.
    """
    from dopplertrack.audio import Spectrogram
    from dopplertrack.doppler import speed_of_sound
    from dopplertrack.search import run_search

    an = DopplerAnalyzer()
    c = speed_of_sound()
    spec_path = ctx.cache.path("media", f"{bundle.info.digest}-{key_for('spec', F_LO, F_HI)}.npz")
    if not spec_path.exists():
        return None
    sp = Spectrogram.load(spec_path)
    dets = an._detect(sp, ctx, c)
    pair = choose_pair([d for d in dets if d.kind == "aircraft"])
    if pair is None:
        return None
    ev1, ev2, _ = pair
    box = BBox.around(lat, lon, 30.0)
    idx = an._day_index(day, box, ctx)
    elev = 0.0
    if not ctx.offline:
        from dopplertrack.terrain import Terrain

        elev = float(Terrain(zoom=12, cache_dir=str(ctx.cache.dir("dem"))).elevation([lat], [lon])[0])
    res = run_search(
        sp, _to_event_fit(ev1, c), _to_event_fit(ev2, c), idx,
        points=([lat], [lon], [elev]), workers=ctx.workers, log=ctx.log,
    )
    if res is None or not len(res):
        return None
    row = res.sort_values("score", ascending=False).iloc[0]
    return {"lat": lat, "lon": lon, "elev": elev, "score": float(row.score),
            "icao1": str(row.icao1), "icao2": str(row.icao2)}


#: The single registered instance. The CLI reconfigures this rather than registering a
#: second one, so `--detector` and the registry can never disagree about which is in use.
ANALYZER = DopplerAnalyzer()

_env_detector = os.environ.get("AEROLOCATE_DOPPLER_DETECTOR")
if _env_detector in ("dopplertrack", "matched", "both"):
    ANALYZER.config.detector = _env_detector

register(ANALYZER)
