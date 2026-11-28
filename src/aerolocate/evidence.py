"""The evidence contract — the only interface between an analyzer and the fusion layer.

Adding a modality to AeroLocate means writing one class with two methods. That is the whole
extension surface, and it is deliberately small (DESIGN.md §3.1).

The split between the two methods is the crux of the design:

* ``propose()`` — "here is where I think it is". Only analyzers that can *generate*
  hypotheses implement this: Doppler ranks ground points, EXIF reads a GPS tag, thunder
  triangulates off located strikes, celestial solves a position. These seed the search.
* ``log_likelihood(lat, lon, t)`` — "how well does this hypothesis fit what I measured?".
  Every analyzer that can *score* a hypothesis implements this, including ones that could
  never have generated it: a shadow angle, a weather archive, an OCR'd language.

The sign convention
-------------------

Values returned by ``log_likelihood`` are **log-likelihood ratios against an uninformed
baseline**, not penalties:

* ``0.0`` — *no information*. The module cannot say anything about this hypothesis, either
  because it found nothing or because the hypothesis lies outside its field of view.
* ``> 0`` — this hypothesis is **positively supported**. The magnitude is log-odds gained,
  bounded by the evidence's ``strength``.
* ``< 0`` — this hypothesis is **positively contradicted** by what was measured. Bounded by
  the evidence's ``exclusion``.

Getting this wrong is subtle and fatal, and the first version of this file got it wrong. If
every module returns only penalties (``<= 0``), then a hypothesis that *no module has an
opinion about* scores exactly ``0`` and therefore **beats every hypothesis any module
supports**. Fusion then reliably picks empty ocean. The fix is that evidence must *raise*
the likelihood where it agrees, so agreement outranks ignorance.

Both bounds are finite on purpose. An unbounded Gaussian log-likelihood lets one module
dominate the sum arbitrarily — a GPS tag with σ = 10 m is worth about +26 log units against
a global prior, which no amount of physics can outvote. Bounding the contribution is how
"metadata is trivially forged, so physics must be able to outvote it" (DESIGN.md §4.6) is
expressed as arithmetic rather than as a hope. It is the standard robust-mixture treatment:
with some probability the evidence is simply wrong, which caps what it can ever contribute.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

#: Default bounds on how much one piece of evidence may contribute, in log units.
#: ``STRENGTH`` is the most it can add where it agrees completely; ``EXCLUSION`` the most it
#: can subtract where it is certain the hypothesis is wrong. Compare with the module weights
#: in :data:`aerolocate.fusion.DEFAULT_WEIGHTS`: a Doppler fix at weight 1.6 and strength 8
#: contributes up to +12.8, which two or three agreeing lesser modalities can rival but a
#: single forged GPS tag (0.8 x 8 = +6.4) cannot override.
STRENGTH = 8.0
EXCLUSION = 4.0


def bounded_support(support, strength: float = STRENGTH, exclusion: float = EXCLUSION):
    """Map an agreement score in ``[0, 1]`` to a bounded log-likelihood ratio.

    ``support = 1`` (perfect agreement) gives ``+strength``; ``support = 0`` (the measurement
    positively rules this hypothesis out) gives ``-exclusion``. The crossing point is at
    ``support = exclusion / (strength + exclusion)``.

    Callers must pass ``0.0`` through *without* calling this function wherever the module is
    out of its field of view — "I cannot see there" is not the same statement as "it is not
    there", and conflating them is how a regional data source silently vetoes half the world.
    """
    s = np.clip(np.asarray(support, float), 0.0, 1.0)
    return strength * s - exclusion * (1.0 - s)


class EvidenceKind(StrEnum):
    #: A specific place, with an uncertainty radius. Generates proposals.
    POINT = "point"
    #: A bounded area with no preferred point inside it.
    REGION = "region"
    #: A continuous constraint that can only score, not generate (shadow, weather).
    SURFACE = "surface"
    #: A constraint on *when*, not where (ENF, moon phase).
    TIME = "time"
    #: A prior over named regions — countries, grids, Köppen zones (OCR, 50/60 Hz).
    CATEGORICAL = "categorical"
    #: Says something about the *device*, not the place (PRNU). Never enters fusion.
    DEVICE = "device"
    #: The analyzer ran and found nothing. Recorded so the report can say so.
    NEGATIVE = "negative"


@dataclass(frozen=True)
class Proposal:
    """A seed hypothesis. ``log_weight`` is a relative log-prior, not a probability."""

    lat: float
    lon: float
    t: float | None = None          # POSIX seconds, None when the analyzer has no time opinion
    log_weight: float = 0.0
    sigma_m: float = 1000.0         # how far off this seed might be, for local refinement
    label: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TimeWindow:
    """A closed time interval with a confidence. ``p`` is the analyzer's own false-match rate
    where it can compute one (ENF does, from a permutation null), else ``None``."""

    start: float
    end: float
    p: float | None = None
    label: str = ""

    @property
    def mid(self) -> float:
        return 0.5 * (self.start + self.end)

    @property
    def span_s(self) -> float:
        return self.end - self.start

    def contains(self, t) -> np.ndarray:
        t = np.asarray(t, float)
        return (t >= self.start) & (t <= self.end)


@dataclass
class Evidence:
    """One finding from one analyzer.

    ``confidence`` is the analyzer's own self-assessment in 0..1 and is for the *reader*.
    ``weight`` is the fusion multiplier and is for the *algorithm*; it comes from
    configuration, not from the analyzer, so that no module can promote itself. Keeping
    them separate is what makes `fusion.explain()` meaningful.
    """

    analyzer: str
    kind: EvidenceKind
    summary: str
    confidence: float = 0.5
    weight: float = 1.0
    detail: dict[str, Any] = field(default_factory=dict)
    artifacts: list[Path] = field(default_factory=list)
    #: Set when the analyzer declined to run, with the reason. Still reported.
    skipped: str | None = None
    #: True when ``log_likelihood`` genuinely varies with *both* position and time — a shadow
    #: angle, a lunar altitude, a thunder arrival, an archived cloud cover. Purely spatial
    #: evidence (a GPS tag, a Doppler fix) and purely temporal evidence (an ENF match) do not
    #: couple them, and fusion can then collapse the time axis and spend the whole hypothesis
    #: budget on spatial resolution. Getting this wrong only costs resolution, never
    #: correctness, so the default is the conservative one.
    couples_time: bool = False

    # ------------------------------------------------------------------ fusion interface

    def propose(self) -> list[Proposal]:
        """Seed hypotheses. Empty for purely discriminative evidence."""
        return []

    def log_likelihood(self, lat, lon, t) -> np.ndarray:
        """Log-likelihood ratio for each hypothesis, under the sign convention above:
        ``0`` = no information, ``> 0`` = supported, ``< 0`` = contradicted.

        ``lat``, ``lon`` and ``t`` are equal-length arrays; ``t`` entries may be ``nan``
        where no time hypothesis exists, and an implementation must tolerate that by
        returning ``0.0`` for those rows rather than propagating the ``nan``.
        """
        return np.zeros(np.shape(np.asarray(lat, float)))

    def time_windows(self) -> list[TimeWindow]:
        """Time constraints this evidence implies, for seeding the time axis."""
        return []

    def regions(self) -> dict[str, float]:
        """``{region_code: log_prior}`` for CATEGORICAL evidence (ISO-3166 alpha-2, or a
        named grid/zone). Empty otherwise."""
        return {}

    # ------------------------------------------------------------------ serialisation

    def to_dict(self) -> dict[str, Any]:
        return {
            "analyzer": self.analyzer,
            "kind": str(self.kind),
            "summary": self.summary,
            "confidence": round(float(self.confidence), 4),
            "weight": round(float(self.weight), 4),
            "skipped": self.skipped,
            "detail": _jsonsafe(self.detail),
            "artifacts": [str(p) for p in self.artifacts],
            "proposals": [p.as_dict() for p in self.propose()],
            "time_windows": [asdict(w) for w in self.time_windows()],
            "regions": {k: round(float(v), 4) for k, v in self.regions().items()},
        }

    def reweighted(self, weight: float) -> Evidence:
        return replace(self, weight=weight)


# --------------------------------------------------------------------- concrete base kinds


@dataclass
class PointEvidence(Evidence):
    """A place with an isotropic Gaussian uncertainty. EXIF GPS, a solved celestial fix."""

    lat: float = 0.0
    lon: float = 0.0
    sigma_m: float = 1000.0
    t: float | None = None
    t_sigma_s: float | None = None
    strength: float = STRENGTH
    exclusion: float = EXCLUSION

    def propose(self) -> list[Proposal]:
        return [
            Proposal(
                self.lat,
                self.lon,
                self.t,
                log_weight=0.0,
                sigma_m=self.sigma_m,
                label=f"{self.analyzer}:point",
            )
        ]

    def log_likelihood(self, lat, lon, t) -> np.ndarray:
        from .geo import haversine_m

        d = haversine_m(np.asarray(lat, float), np.asarray(lon, float), self.lat, self.lon)
        support = np.exp(-0.5 * (d / max(self.sigma_m, 1.0)) ** 2)
        ll = bounded_support(support, self.strength, self.exclusion)
        if self.t is not None and self.t_sigma_s:
            tt = np.asarray(t, float)
            ts = np.exp(-0.5 * ((tt - self.t) / self.t_sigma_s) ** 2)
            # a hypothesis with no time at all is not contradicted by a timestamp, so it
            # abstains rather than taking the full exclusion
            ll = ll + np.where(np.isfinite(tt), bounded_support(ts, self.strength, self.exclusion), 0.0)
        return ll

    def time_windows(self) -> list[TimeWindow]:
        if self.t is None:
            return []
        s = self.t_sigma_s or 60.0
        return [TimeWindow(self.t - 3 * s, self.t + 3 * s, label=f"{self.analyzer}:exif-time")]


@dataclass
class RankedPointsEvidence(Evidence):
    """A ranked candidate list with scores on an arbitrary monotone scale — the Doppler
    module's natural output.

    Scores are converted to log-likelihoods by subtracting the maximum and dividing by a
    ``scale`` fitted from the spread of the candidates themselves, so an analyzer does not
    have to know what units fusion wants. This is the same reasoning as the verdict's null
    distribution: the only calibration available is the spread of the wrong answers.
    """

    points: list[tuple[float, float, float]] = field(default_factory=list)  # (lat, lon, score)
    sigma_m: float = 200.0
    t: float | None = None
    scale: float | None = None
    strength: float = STRENGTH
    exclusion: float = EXCLUSION
    _tree: Any = field(default=None, repr=False, compare=False)

    def _scale(self) -> float:
        if self.scale is not None:
            return max(float(self.scale), 1e-9)
        s = np.array([p[2] for p in self.points], float)
        if len(s) < 4:
            return 1.0
        # robust spread of the non-winning candidates: they are the null distribution
        rest = np.sort(s)[::-1][1:]
        spread = float(np.quantile(rest, 0.84) - np.quantile(rest, 0.16)) / 2.0
        return max(spread, 1e-6)

    def propose(self) -> list[Proposal]:
        if not self.points:
            return []
        sc = np.array([p[2] for p in self.points], float)
        k = self._scale()
        return [
            Proposal(
                float(la),
                float(lo),
                self.t,
                log_weight=float((s - sc.max()) / k),
                sigma_m=self.sigma_m,
                label=f"{self.analyzer}:#{i + 1}",
            )
            for i, (la, lo, s) in enumerate(self.points)
        ]

    def _kdtree(self):
        """KD-tree over the candidates in ECEF metres.

        The naive form of this method looped over every candidate and computed a haversine
        against every hypothesis: a continental Doppler search returning a few hundred
        candidates, crossed with a few hundred thousand hypotheses, is a quarter of a billion
        trig-heavy distance evaluations per fusion pass, and it dominated the run time by an
        order of magnitude. A KD-tree over ECEF makes it a bounded nearest-neighbour query.
        Euclidean distance in ECEF is the chord rather than the arc, which differs from the
        great-circle distance by under a millimetre at the ranges that matter here.
        """
        if self._tree is None:
            from scipy.spatial import cKDTree

            from .geo import lla_to_ecef

            pts = np.array(self.points, float)
            xyz = lla_to_ecef(pts[:, 0], pts[:, 1], np.zeros(len(pts)))
            self._tree = (cKDTree(xyz), pts)
        return self._tree

    def log_likelihood(self, lat, lon, t) -> np.ndarray:
        """Support from the best-matching nearby candidate.

        A candidate contributes ``exp(relative score) x exp(-(d/sigma)^2 / 2)``: it must be
        both *close* to the hypothesis and *good* relative to the top candidate. The best
        such product over the nearest few candidates becomes the agreement score.

        Only the 16 nearest candidates are examined. A distant candidate cannot win however
        high it scored: at ``sigma = 200 m``, being 2 km away costs ``exp(-50)``, which no
        achievable score difference recovers.
        """
        from .geo import lla_to_ecef

        lat = np.asarray(lat, float)
        lon = np.asarray(lon, float)
        if not self.points:
            return np.zeros(lat.shape)
        tree, pts = self._kdtree()
        k = self._scale()
        smax = pts[:, 2].max()
        rel = np.exp(np.clip((pts[:, 2] - smax) / k, -40.0, 0.0))

        q = lla_to_ecef(lat.ravel(), lon.ravel(), np.zeros(lat.size))
        nk = min(16, len(pts))
        dist, idx = tree.query(q, k=nk)
        dist = np.atleast_2d(dist.reshape(lat.size, nk))
        idx = np.atleast_2d(idx.reshape(lat.size, nk))
        geom = np.exp(-0.5 * (dist / max(self.sigma_m, 1.0)) ** 2)
        support = (rel[idx] * geom).max(axis=1).reshape(lat.shape)
        return bounded_support(support, self.strength, self.exclusion)


@dataclass
class TimeEvidence(Evidence):
    """A constraint on when, not where. ENF's primary output."""

    windows: list[TimeWindow] = field(default_factory=list)
    strength: float = 4.0
    #: ENF's value is mostly *exclusionary* — ruling out every other minute of the day is a
    #: far stronger statement than endorsing one — so exclusion exceeds strength here.
    exclusion: float = 6.0

    def time_windows(self) -> list[TimeWindow]:
        return list(self.windows)

    def log_likelihood(self, lat, lon, t) -> np.ndarray:
        tt = np.asarray(t, float)
        if not self.windows:
            return np.zeros(np.shape(np.asarray(lat, float)))
        # soft box: flat inside any window, Gaussian shoulders of the window's own width
        best = np.zeros(tt.shape)
        for w in self.windows:
            outside = np.maximum(w.start - tt, 0.0) + np.maximum(tt - w.end, 0.0)
            best = np.maximum(best, np.exp(-0.5 * (outside / max(w.span_s, 1.0)) ** 2))
        return np.where(np.isfinite(tt), bounded_support(best, self.strength, self.exclusion), 0.0)


@dataclass
class CategoricalEvidence(Evidence):
    """A log-prior over named regions. OCR script/language, 50-vs-60 Hz, Köppen zone.

    Fusion turns this into a spatial field by point-in-region lookup. The region codes are
    resolved by :mod:`aerolocate.regions`; an unknown code contributes nothing rather than
    raising, because a new visual cue should never be able to break a run.
    """

    priors: dict[str, float] = field(default_factory=dict)
    #: A regional cue prunes; it must never be able to veto a physical fix on its own, so
    #: both bounds are modest. A whole continent ruled out at -2 is a nudge, not a verdict.
    strength: float = 2.0
    exclusion: float = 2.0

    def regions(self) -> dict[str, float]:
        return dict(self.priors)

    def log_likelihood(self, lat, lon, t) -> np.ndarray:
        from .regions import region_support

        support = region_support(self.priors, lat, lon)
        if support is None:                 # no code resolved to geometry: abstain entirely
            return np.zeros(np.shape(np.asarray(lat, float)))
        return bounded_support(support, self.strength, self.exclusion)


@dataclass
class SurfaceEvidence(Evidence):
    """A constraint defined only by a scoring function — the shadow and weather modules.

    ``fn(lat, lon, t) -> log-likelihood array``. Not serialised (a closure cannot be), so
    ``detail`` must carry whatever a report needs to redraw it.
    """

    fn: Any = None

    def log_likelihood(self, lat, lon, t) -> np.ndarray:
        if self.fn is None:
            return np.zeros(np.shape(np.asarray(lat, float)))
        out = np.asarray(self.fn(lat, lon, t), float)
        return np.where(np.isfinite(out), out, 0.0)


# ------------------------------------------------------------------------------- utilities


def _jsonsafe(obj: Any) -> Any:
    """Coerce numpy scalars, arrays, paths and non-finite floats into JSON-safe values.

    Non-finite floats matter: ``json.dumps`` emits bare ``NaN`` and ``Infinity``, which are
    not valid JSON and break every strict parser downstream.
    """
    if isinstance(obj, dict):
        return {str(k): _jsonsafe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonsafe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonsafe(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else round(f, 8)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, StrEnum):
        return str(obj)
    return obj


def dump_evidence(evidence: Sequence[Evidence], path: str | Path, extra: dict | None = None) -> Path:
    """Write ``evidence.json``, responsible-use notice included."""
    from .responsible import SHORT

    payload = {
        "tool": "aerolocate",
        "responsible_use": SHORT,
        "evidence": [e.to_dict() for e in evidence],
    }
    if extra:
        payload.update(_jsonsafe(extra))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=1, allow_nan=False), encoding="utf-8")
    return p
