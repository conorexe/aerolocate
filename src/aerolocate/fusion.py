"""Combine evidence from every analyzer into one ranked list with a calibrated verdict.

The algorithm (DESIGN.md §3.2):

1. **Propose.** Gather seed hypotheses from the generative analyzers.
2. **Seed.** Hypothesis set = proposals, plus a jittered cloud around each so a nearby
   optimum is reachable, plus a coarse grid when proposals are few or absent.
3. **Evaluate.** Sum every analyzer's ``log_likelihood`` × ``weight`` over the set.
4. **Rank**, then refine the best few on a shrinking local grid.
5. **Judge** with the null-distribution verdict.
6. **Report** the 95 % credible-region area for the fusion *and for each module alone*, so
   "did combining the evidence actually narrow anything down?" is answered with a number.

Two design rules do most of the work here:

* **Abstention is not evidence.** A module returns ``0.0`` where it has no opinion. Summing
  log-likelihoods therefore means "every module that has something to say, says it", and a
  module's field of view never costs a hypothesis anything.
* **Weights are configuration, never self-assessed.** An analyzer reports its own
  ``confidence`` for a human to read, but the multiplier fusion applies comes from
  :data:`DEFAULT_WEIGHTS`. No module can promote itself, and :func:`explain` can therefore
  attribute the winner's score honestly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .evidence import Evidence, EvidenceKind, Proposal, TimeWindow
from .geo import GLOBE, BBox, credible_region_km2, equal_area_grid
from .verdict import Verdict
from .verdict import verdict as compute_verdict

#: Fusion reliability multipliers. These are **hand-set priors, not learned** — there is no
#: labelled multi-modal corpus to fit them on (DESIGN.md §8, open question 3). The ordering
#: encodes how much independent, physically-grounded information each modality carries:
#:
#: * Doppler highest: a validated continental-scale fix with its own statistical verdict.
#: * EXIF deliberately *below* physical evidence, at 0.8, despite being the most precise
#:   single number available — metadata is trivially forged, so physics must be able to
#:   outvote it rather than being averaged with it.
#: * Weather and visual cues low: they prune, they do not locate.
DEFAULT_WEIGHTS: dict[str, float] = {
    "doppler": 1.6,
    "thunder": 1.2,
    "celestial": 1.1,
    "shadow": 1.0,
    "enf": 1.0,
    "aircraft_visual": 0.9,
    "exif": 0.8,
    "weather": 0.5,
    "visual_cues": 0.4,
    "acoustics": 0.2,
    "device": 0.0,          # device identity is not location; never enters the sum
}
DEFAULT_WEIGHT = 0.5

#: Hard ceiling on hypotheses evaluated, so a global grid crossed with a long time window
#: cannot silently turn into a 100-million-row array.
MAX_HYPOTHESES = 400_000
#: Points drawn around each proposal, to give a nearby optimum a basin of attraction.
JITTER_PER_PROPOSAL = 24
#: Ceiling on candidate times. No module asks for finer: shadow's consumer resolution is
#: minutes, and ENF has already fixed the clock to seconds before fusion runs.
MAX_TIME_SAMPLES = 180
#: Floor on the spacing of candidate times, seconds.
#:
#: Derived from the physics rather than chosen: within 10 s the sun moves 0.04 degrees, far
#: below any shadow measurement's uncertainty; the moon moves less; archived weather is
#: hourly; and thunder matching tolerates 12 s of acoustic refraction anyway. A 2-minute
#: window at 1 s steps asked for 121 candidate times and starved the spatial grid by 16x,
#: for a constraint that is identical across all of them.
MIN_TIME_STEP_S = 10.0
#: Minimum separation between reported candidates, km. Fusion deliberately evaluates dense
#: clusters around each proposal, so an unthinned table is ten copies of one answer.
REPORT_MIN_SEP_KM = 1.0


@dataclass
class FusionResult:
    lat: np.ndarray
    lon: np.ndarray
    t: np.ndarray
    total: np.ndarray                           # fused log-likelihood
    per_analyzer: dict[str, np.ndarray]         # weighted contribution of each
    verdict: Verdict
    region_km2: float                           # 95 % credible region of the fusion
    region_km2_single: dict[str, float]         # ... and of each module alone
    used_grid: bool
    notes: list[str] = field(default_factory=list)

    @property
    def order(self) -> np.ndarray:
        return np.argsort(-self.total)

    def top(self, n: int = 10, min_sep_km: float = REPORT_MIN_SEP_KM) -> list[dict[str, Any]]:
        """The best ``n`` candidates, thinned so each row is a *distinct place*.

        Without the thinning, fusion's jitter cloud around a proposal (or a tie across a
        whole grid, which is what purely temporal evidence produces) fills the table with
        identical rows — ten copies of one answer, which reads as ten independent findings.
        """
        from .verdict import thin_by_distance

        if not len(self.total):
            return []
        keep = thin_by_distance(self.lat, self.lon, self.total, min_km=min_sep_km,
                                max_keep=max(n * 4, 40))
        out = []
        for rank, i in enumerate(keep[:n], start=1):
            row = {
                "rank": rank,
                "lat": round(float(self.lat[i]), 6),
                "lon": round(float(self.lon[i]), 6),
                "score": round(float(self.total[i]), 4),
            }
            if np.isfinite(self.t[i]):
                row["t"] = float(self.t[i])
            row["contributions"] = {
                k: round(float(v[i]), 4)
                for k, v in self.per_analyzer.items()
                if abs(float(v[i])) > 1e-9
            }
            out.append(row)
        return out

    def explain(self) -> str:
        """Which modules actually drove the winner. Read this before believing a result."""
        if not len(self.total):
            return "no hypotheses were scored"
        i = int(self.order[0])
        parts = sorted(
            ((k, float(v[i])) for k, v in self.per_analyzer.items()),
            key=lambda kv: -abs(kv[1]),
        )
        shown = [f"{k} {v:+.3f}" for k, v in parts if abs(v) > 1e-9]
        if not shown:
            return "no module expressed an opinion about the winner"
        narrowing = ""
        if np.isfinite(self.region_km2) and self.region_km2_single:
            best_single = min(
                (v for v in self.region_km2_single.values() if np.isfinite(v)), default=float("nan")
            )
            if np.isfinite(best_single) and best_single > 0:
                narrowing = (
                    f"; fusion's 95% region is {self.region_km2:,.0f} km² against "
                    f"{best_single:,.0f} km² for the best single module "
                    f"({best_single / max(self.region_km2, 1e-9):.1f}x narrower)"
                )
        return "winner driven by " + ", ".join(shown) + narrowing

    def to_dict(self, n: int = 10) -> dict[str, Any]:
        return {
            "verdict": self.verdict.to_dict(),
            "explanation": self.explain(),
            "candidates": self.top(n),
            "hypotheses": int(len(self.total)),
            "used_fallback_grid": bool(self.used_grid),
            "credible_region_km2": None if not np.isfinite(self.region_km2) else round(self.region_km2, 2),
            "credible_region_km2_per_analyzer": {
                k: (None if not np.isfinite(v) else round(v, 2)) for k, v in self.region_km2_single.items()
            },
            "notes": self.notes,
        }


# ------------------------------------------------------------------------ hypothesis seeding


def _jitter(p: Proposal, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A small isotropic cloud around a proposal, in metres converted to degrees."""
    from .geo import DEG_PER_M_LAT

    r = p.sigma_m * np.sqrt(rng.random(n))
    th = rng.random(n) * 2 * np.pi
    dlat = (r * np.cos(th)) * DEG_PER_M_LAT
    scale = max(np.cos(np.radians(min(abs(p.lat), 89.0))), 1e-3)
    dlon = (r * np.sin(th)) * DEG_PER_M_LAT / scale
    return p.lat + dlat, p.lon + dlon


def _time_axis(windows: Sequence[TimeWindow], proposals: Sequence[Proposal], max_n: int) -> np.ndarray:
    """Candidate times, from time evidence first, then proposal times, else nothing.

    Returning ``[nan]`` means "no time hypothesis" — every module must tolerate that and
    abstain rather than propagate the nan (see ``Evidence.log_likelihood``).
    """
    times: list[np.ndarray] = []
    for w in windows:
        span = max(w.span_s, 1.0)
        # resolution scales with the window: a 10-minute ENF window deserves seconds, a
        # whole-day EXIF window does not
        step = max(span / 600.0, MIN_TIME_STEP_S)
        times.append(np.arange(w.start, w.end + step, step))
    for p in proposals:
        if p.t is not None and np.isfinite(p.t):
            times.append(np.array([float(p.t)]))
    if not times:
        return np.array([np.nan])
    t = np.unique(np.concatenate(times))
    if len(t) > max_n:
        t = t[np.linspace(0, len(t) - 1, max_n).astype(int)]
    return t


def build_hypotheses(
    evidence: Sequence[Evidence],
    box: BBox | None = None,
    grid_km: float = 50.0,
    max_hypotheses: int = MAX_HYPOTHESES,
    seed: int = 0,
    time_windows: Sequence[TimeWindow] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, list[str]]:
    """``(lat, lon, t, used_grid, notes)`` — the set fusion will score.

    ``time_windows`` seeds the time axis from outside the evidence — a ``--day`` or ``--utc``
    the user supplied, or a livestream's start time. These define the hypothesis *space*;
    they deliberately do not score anything, because the search space and the likelihood are
    different things and conflating them would let an assumption masquerade as a measurement.

    Omitting this was a real bug: a user-supplied time lived only in ``Hints``, fusion built
    its time axis from evidence alone, every hypothesis came out with ``t = nan``, and the
    shadow module — which cannot score a hypothesis that has no time — abstained everywhere.
    The result was a confident-looking answer 3,678 km from a known truth.
    """
    rng = np.random.default_rng(seed)
    notes: list[str] = []
    proposals = [p for e in evidence for p in e.propose()]
    windows = [w for e in evidence for w in e.time_windows()] + list(time_windows or [])

    # --- seeds: the proposed points and a cloud around each. Never thinned.
    #
    # An earlier version thinned the whole hypothesis set uniformly to fit the budget, which
    # deleted most of the proposals — the only hypotheses anyone had a reason to suggest —
    # and left a search over grid filler. The budget is now spent on seeds first and grid
    # filler takes whatever is left.
    seed_lat: list[np.ndarray] = []
    seed_lon: list[np.ndarray] = []
    for p in proposals:
        seed_lat.append(np.array([p.lat]))
        seed_lon.append(np.array([p.lon]))
        if p.sigma_m > 0:
            jla, jlo = _jitter(p, JITTER_PER_PROPOSAL, rng)
            seed_lat.append(jla)
            seed_lon.append(jlo)
    s_lat = np.concatenate(seed_lat) if seed_lat else np.empty(0)
    s_lon = np.concatenate(seed_lon) if seed_lon else np.empty(0)

    # --- the time axis
    #
    # Spatial resolution is spent before temporal resolution. An earlier version sized the
    # time axis first, and on a 10-minute ENF window at 1 s steps it took 600 of the 400,000
    # hypotheses per grid point — which coarsened a global grid by 300x, to 15,000 km cells.
    # Time resolution beyond what any module needs is pure waste: the finest-grained consumer
    # (shadow) works in minutes, and the ENF match has already fixed the clock to seconds
    # before fusion ever runs.
    couples = any(getattr(e, "couples_time", False) for e in evidence)
    if couples:
        t_axis = _time_axis(windows, proposals, MAX_TIME_SAMPLES)
    else:
        # Nothing scores position and time jointly, so a time axis buys no spatial
        # resolution and costs it linearly. One representative time, and the whole budget
        # goes to space.
        full = _time_axis(windows, proposals, MAX_TIME_SAMPLES)
        t_axis = np.array([float(np.median(full))]) if np.any(np.isfinite(full)) else np.array([np.nan])
        if len(full) > 1:
            notes.append(
                "no module scores position and time jointly, so the time axis was collapsed "
                "to one representative instant and the whole budget spent on spatial detail"
            )
    n_t = max(len(t_axis), 1)
    if len(s_lat) * n_t > max_hypotheses:
        n_t = max(1, max_hypotheses // max(len(s_lat), 1))
        t_axis = t_axis[np.linspace(0, len(t_axis) - 1, n_t).astype(int)]
        notes.append(
            f"time axis thinned to {n_t} sample(s): the proposals alone fill the budget"
        )
    space_budget = max(64, max_hypotheses // n_t)

    # --- grid filler
    used_grid = len(proposals) < 8
    g_lat = np.empty(0)
    g_lon = np.empty(0)
    gbox = box or (GLOBE if used_grid else None)
    if used_grid or box is not None:
        assert gbox is not None
        g_lat, g_lon = equal_area_grid(gbox, grid_km)
        allowed = max(0, space_budget - len(s_lat))
        if len(g_lat) > allowed:
            if allowed < 16:
                g_lat, g_lon = np.empty(0), np.empty(0)
                notes.append(
                    f"the {len(proposals)} proposals and {n_t} candidate times fill the "
                    f"hypothesis budget, so no background grid was added"
                )
            else:
                step = int(np.ceil(len(g_lat) / allowed))
                g_lat, g_lon = g_lat[::step], g_lon[::step]
                notes.append(
                    f"background grid coarsened {step}x (to about {grid_km * step:.0f} km) "
                    f"to stay under {max_hypotheses:,} hypotheses"
                )
    if used_grid:
        notes.append(
            f"only {len(proposals)} hypotheses were proposed, so a grid over "
            f"{(gbox or GLOBE).area_km2():,.0f} km² was searched; expect a region, not a point"
        )

    lat = np.concatenate([s_lat, g_lat])
    lon = ((np.concatenate([s_lon, g_lon]) + 180.0) % 360.0) - 180.0
    if box is not None:
        keep = box.contains(lat, lon)
        if keep.sum() >= 4:
            lat, lon = lat[keep], lon[keep]
        else:
            notes.append("the requested bbox excluded almost every hypothesis; it was ignored")

    n_space = len(lat)
    if n_space == 0:
        return np.empty(0), np.empty(0), np.empty(0), used_grid, notes + ["no hypotheses"]
    lat_f = np.repeat(lat, n_t)
    lon_f = np.repeat(lon, n_t)
    t_f = np.tile(t_axis, n_space)
    return lat_f, lon_f, t_f, used_grid, notes


# ----------------------------------------------------------------------------- the fusion


def _weight_for(e: Evidence, weights: dict[str, float]) -> float:
    if e.skipped or e.kind in (EvidenceKind.DEVICE, EvidenceKind.NEGATIVE):
        return 0.0
    return float(weights.get(e.analyzer, DEFAULT_WEIGHT)) * float(e.weight)


def evaluate(
    evidence: Sequence[Evidence],
    lat: np.ndarray,
    lon: np.ndarray,
    t: np.ndarray,
    weights: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Weighted sum of every analyzer's log-likelihood, plus the per-analyzer breakdown.

    An analyzer that raises is reported and skipped rather than failing the run: a crash in
    the OCR cue must not lose a good Doppler fix.
    """
    weights = weights or DEFAULT_WEIGHTS
    total = np.zeros(lat.shape, float)
    per: dict[str, np.ndarray] = {}
    for e in evidence:
        w = _weight_for(e, weights)
        if w == 0.0:
            continue
        try:
            ll = np.asarray(e.log_likelihood(lat, lon, t), float)
        except Exception as exc:                       # noqa: BLE001  (isolate analyzer faults)
            per.setdefault(f"{e.analyzer}!error", np.zeros(lat.shape))
            e.detail["fusion_error"] = f"{type(exc).__name__}: {exc}"
            continue
        ll = np.where(np.isfinite(ll), ll, 0.0)
        if ll.shape != lat.shape:
            ll = np.broadcast_to(ll, lat.shape).copy()
        contrib = w * ll
        per[e.analyzer] = per.get(e.analyzer, np.zeros(lat.shape)) + contrib
        total += contrib
    return total, per


def refine(
    evidence: Sequence[Evidence],
    lat0: float,
    lon0: float,
    t0: float,
    weights: dict[str, float] | None = None,
    half_m: float = 2000.0,
    rounds: int = 5,
    per_side: int = 7,
) -> tuple[float, float, float]:
    """Shrinking local grid search around one candidate.

    A gradient-free shrinking grid rather than Nelder–Mead: the fused objective is full of
    exact plateaus (every abstaining module contributes a flat zero), and simplex methods
    stall on those in ways that are hard to detect.
    """
    from .geo import DEG_PER_M_LAT

    best = (lat0, lon0, t0)
    half = half_m
    for _ in range(rounds):
        dlat = half * DEG_PER_M_LAT
        dlon = dlat / max(np.cos(np.radians(min(abs(best[0]), 89.0))), 1e-3)
        la = np.linspace(best[0] - dlat, best[0] + dlat, per_side)
        lo = np.linspace(best[1] - dlon, best[1] + dlon, per_side)
        LA, LO = np.meshgrid(la, lo, indexing="ij")
        flat_la, flat_lo = LA.ravel(), LO.ravel()
        tt = np.full(flat_la.shape, best[2], float)
        total, _ = evaluate(evidence, flat_la, flat_lo, tt, weights)
        i = int(np.argmax(total))
        best = (float(flat_la[i]), float(flat_lo[i]), best[2])
        half /= 3.0
    return best


def fuse(
    evidence: Sequence[Evidence],
    box: BBox | None = None,
    weights: dict[str, float] | None = None,
    grid_km: float = 50.0,
    max_hypotheses: int = MAX_HYPOTHESES,
    refine_top: int = 5,
    exclusion_km: float = 5.0,
    seed: int = 0,
    time_windows: Sequence[TimeWindow] | None = None,
) -> FusionResult:
    """Run the whole fusion: seed, score, rank, refine, judge, measure."""
    weights = weights or DEFAULT_WEIGHTS
    live = [e for e in evidence if not e.skipped]
    lat, lon, t, used_grid, notes = build_hypotheses(
        live, box=box, grid_km=grid_km, max_hypotheses=max_hypotheses, seed=seed,
        time_windows=time_windows,
    )
    total, per = evaluate(live, lat, lon, t, weights)

    # local refinement of the best few, appended as extra hypotheses so the verdict judges
    # them against the same null as everything else
    if refine_top and len(total):
        order = np.argsort(-total)[:refine_top]
        extra: list[tuple[float, float, float]] = []
        for i in order:
            extra.append(refine(live, float(lat[i]), float(lon[i]), float(t[i]), weights))
        if extra:
            ela = np.array([e[0] for e in extra])
            elo = np.array([e[1] for e in extra])
            et = np.array([e[2] for e in extra])
            etot, eper = evaluate(live, ela, elo, et, weights)
            lat = np.concatenate([lat, ela])
            lon = np.concatenate([lon, elo])
            t = np.concatenate([t, et])
            total = np.concatenate([total, etot])
            for k in set(per) | set(eper):
                a = per.get(k, np.zeros(len(total) - len(etot)))
                b = eper.get(k, np.zeros(len(etot)))
                per[k] = np.concatenate([a, b])

    vd = compute_verdict(lat, lon, total, exclusion_km=exclusion_km)

    from .geo import GLOBE

    cap = (box or GLOBE).area_km2()
    region = credible_region_km2(lat, lon, total, max_area_km2=cap)
    singles: dict[str, float] = {}
    for e in live:
        w = _weight_for(e, weights)
        if w == 0.0:
            continue
        ll = per.get(e.analyzer)
        if ll is None or not np.any(np.abs(ll) > 1e-9):
            continue
        singles[e.analyzer] = credible_region_km2(lat, lon, ll, max_area_km2=cap)

    if used_grid:
        notes.append(
            "no analyzer could generate a point hypothesis, so this result is a region. "
            "Treat the top row as the centre of a broad area, not as a position."
        )
    return FusionResult(lat, lon, t, total, per, vd, region, singles, used_grid, notes)
