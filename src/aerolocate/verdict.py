"""Is the winner a location, or just the best of a bad lot?

This is `dopplertrack`'s idea, generalised to multi-modal fusion, and it is the single thing
that keeps AeroLocate's output honest. The reasoning:

    Every search returns a winner — including a search over a region that cannot contain the
    answer. A margin over the runner-up is therefore not a confidence. But at most one scored
    hypothesis is right; all the others are wrong *by construction* and were scored against
    the same media. They are the null distribution **for this input**: what a wrong answer
    looks like here. Fit an exponential to the upper tail of the wrong hypotheses, and the
    spacing between the two largest draws from such a tail is itself exponential with the
    same mean, so

        p = exp(-gap / m)

    is the chance a wrong winner would lead the best other wrong hypothesis by the gap
    observed.

Two things change when generalising from "flight pairs" to "any hypothesis":

1. **"Wrong by construction" becomes spatial.** `dopplertrack` excludes pairs that share a
   flight with the winner, since those carry part of its signal. The analogue here is
   distance: a hypothesis 300 m from the winner is the *same answer with jitter*, not an
   independent wrong answer, and including it would shrink the gap to nothing. Hypotheses
   within ``exclusion_km`` of the winner are therefore left out of the null.
2. **The null must be independent draws.** Fusion refines around proposals, which produces
   dense clusters. The null is thinned to one representative per ``exclusion_km`` cluster
   before the tail is fitted, or the "independent draws" assumption behind `p` is simply
   false and `p` comes out far too small.

Thresholds are inherited from upstream, **and so is their warning**: upstream measured that
2 of 20 searches with no right answer among the candidates were still called "located". So
``p < 0.1`` is a weak claim, and :meth:`Verdict.caveat` says so in words on every run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .geo import haversine_m

LOCATED_P = 0.1
AMBIGUOUS_P = 0.5
#: Hypotheses closer than this to the winner are the same answer, not a rival.
EXCLUSION_KM = 5.0
#: Distinct score values the upper tail must contain before an exponential can be fitted to
#: it. Two points define a line through any two values; three is the minimum at which the
#: fit says anything about a *distribution*.
MIN_DISTINCT_TAIL = 3

LOCATED = "located"
AMBIGUOUS = "ambiguous"
NO_MATCH = "no match"
INSUFFICIENT = "insufficient evidence"


@dataclass
class Verdict:
    verdict: str
    p: float                 # chance a wrong winner would lead the next by this gap
    gap: float               # winner score - best independent rival
    tail_width: float        # mean excess of the k best rivals over the threshold
    threshold: float
    k: int
    n_hypotheses: int
    n_null: int
    exclusion_km: float
    winner: dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for key in ("p", "gap", "tail_width", "threshold"):
            v = d[key]
            d[key] = None if not np.isfinite(v) else round(float(v), 6)
        d["caveat"] = self.caveat()
        return d

    def caveat(self) -> str:
        """The sentence that must accompany any verdict quoted out of context."""
        if self.verdict == INSUFFICIENT:
            return (
                "Not enough independent rival hypotheses to judge a winner against. "
                "This is the expected outcome for most media."
            )
        if self.verdict == NO_MATCH:
            return (
                "The best hypothesis does not stand out from the wrong ones. Treat the "
                "ranking as meaningless rather than as a weak answer."
            )
        if self.verdict == AMBIGUOUS:
            return (
                "The winner leads the field, but not by enough to rule out that it is "
                "simply the best of a bad lot. Do not act on this alone."
            )
        return (
            "p < 0.1 is a weak claim, not proof: on the upstream reference implementation, "
            "2 of 20 searches that contained no right answer at all were still called "
            "'located'. Corroborate with an independent modality before believing it."
        )

    def __str__(self) -> str:
        if self.verdict == INSUFFICIENT:
            return f"verdict: {self.verdict} ({self.reason or f'{self.n_null} rivals is too few'})"
        return (
            f"verdict: {self.verdict} (p = {self.p:.2g}) — the winner leads the best "
            f"independent rival by {self.gap:.3f}, against a tail of width "
            f"{self.tail_width:.3f} fitted on the {self.k} best of {self.n_null} rivals"
        )


def thin_by_distance(lat, lon, score, min_km: float, max_keep: int = 4000) -> np.ndarray:
    """Indices of a subset whose members are roughly ``min_km`` apart, best score first.

    Called on the rivals so that one broad likelihood peak sampled a thousand times
    contributes one draw to the null, not a thousand. Without this the "independent draws"
    assumption behind ``p`` is simply false and ``p`` comes out far too small.

    Two stages, because the obvious greedy loop is quadratic and fusion routinely hands this
    function several hundred thousand rows:

    1. **Bin.** Snap to a ``min_km`` lattice (longitude bins widened by ``1/cos(lat)`` so
       cells stay roughly square) and keep the best-scoring point per cell. Pure numpy, one
       pass, and it does nearly all the work.
    2. **Greedy.** Run the exact distance test on the surviving per-cell maxima, which
       removes the neighbouring-cell pairs that binning alone lets through.
    """
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    score = np.asarray(score, float)
    if len(score) == 0:
        return np.array([], int)

    deg = max(min_km, 1e-6) / 111.32
    ylat = np.floor(lat / deg).astype(np.int64)
    scale = np.maximum(np.cos(np.radians(np.clip(lat, -89.0, 89.0))), 1e-3)
    xlon = np.floor(lon * scale / deg).astype(np.int64)
    # one integer key per cell; the lat band is folded in with a large odd multiplier
    cell = ylat * 1_000_003 + xlon
    order = np.argsort(-score, kind="stable")
    _, first = np.unique(cell[order], return_index=True)
    cand = order[np.sort(first)]                       # best point of each cell, best-first
    cand = cand[np.argsort(-score[cand], kind="stable")]
    if len(cand) > max_keep:
        cand = cand[:max_keep]

    keep: list[int] = []
    kla: list[float] = []
    klo: list[float] = []
    for i in cand:
        if keep:
            d = haversine_m(lat[i], lon[i], np.array(kla), np.array(klo)) / 1000.0
            if d.min() < min_km:
                continue
        keep.append(int(i))
        kla.append(float(lat[i]))
        klo.append(float(lon[i]))
    return np.array(keep, int)


def verdict(
    lat,
    lon,
    score,
    exclusion_km: float = EXCLUSION_KM,
    k_frac: float = 0.05,
    k_min: int = 15,
    k_max: int = 100,
    located_p: float = LOCATED_P,
    ambiguous_p: float = AMBIGUOUS_P,
    extra: dict[str, Any] | None = None,
) -> Verdict:
    """Judge the top-scoring hypothesis against the crowd of wrong ones.

    ``score`` is any monotone goodness measure — fused log-likelihood, or a single module's
    score. Higher is better.
    """
    lat = np.asarray(lat, float).ravel()
    lon = np.asarray(lon, float).ravel()
    score = np.asarray(score, float).ravel()
    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(score)
    lat, lon, score = lat[ok], lon[ok], score[ok]
    n = len(score)
    if n == 0:
        return Verdict(
            INSUFFICIENT, float("nan"), float("nan"), float("nan"), float("nan"),
            0, 0, 0, exclusion_km, {}, "no hypotheses were scored",
        )

    w = int(np.argmax(score))
    win = {"lat": float(lat[w]), "lon": float(lon[w]), "score": float(score[w])}
    if extra:
        win.update(extra)

    # rivals: far enough from the winner to be a different answer, then thinned so each
    # contributes one independent draw
    far = haversine_m(lat, lon, lat[w], lon[w]) / 1000.0 >= exclusion_km
    if far.sum() == 0:
        return Verdict(
            INSUFFICIENT, float("nan"), float("nan"), float("nan"), float("nan"),
            0, n, 0, exclusion_km, win,
            f"every hypothesis is within {exclusion_km:g} km of the winner, so there is "
            "nothing independent to judge it against",
        )
    idx = thin_by_distance(lat[far], lon[far], score[far], exclusion_km)
    null = np.sort(score[far][idx])[::-1]

    k = int(np.clip(round(k_frac * len(null)), k_min, k_max))
    if len(null) < k + 5:
        return Verdict(
            INSUFFICIENT, float("nan"), float("nan"), float("nan"), float("nan"),
            k, n, len(null), exclusion_km, win,
            f"{len(null)} independent rival hypotheses is too few to fit a tail "
            f"(needs at least {k + 5})",
        )

    u = float(null[k])
    m = float(np.mean(null[:k] - u))
    gap = float(score[w] - null[0])

    # A degenerate tail cannot calibrate anything. If the best wrong answers all scored the
    # *same*, there is no distribution to fit and `exp(-gap/0)` is a limit, not a measurement.
    #
    # This is not a hypothetical: a lone EXIF GPS tag saturates every distant hypothesis at
    # exactly its exclusion floor, so the rivals tie precisely, and the earlier code reported
    # "located, p = 0" for a single unverified metadata field with nothing corroborating it.
    # The honest reading of a flat null is that the evidence has one favoured point and no
    # discriminating texture — which is a statement about the evidence, not a location.
    distinct = len(np.unique(np.round(null[: max(k, 3)], 9)))
    if distinct < MIN_DISTINCT_TAIL or m <= 0.0:
        return Verdict(
            INSUFFICIENT, float("nan"), gap, m, u, k, n, len(null), exclusion_km, win,
            f"the {k} best rival hypotheses took only {distinct} distinct score(s), so there "
            "is no spread to judge the winner against. This is the signature of a single "
            "point-like piece of evidence — typically one metadata tag — with nothing to "
            "corroborate it",
        )

    p = float(np.exp(-max(gap, 0.0) / m))
    name = LOCATED if p < located_p else AMBIGUOUS if p < ambiguous_p else NO_MATCH
    return Verdict(name, p, gap, m, u, k, n, len(null), exclusion_km, win)
