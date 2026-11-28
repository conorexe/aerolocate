"""The analyzer protocol, the registry, and the hints that flow between passes.

An analyzer is a class with two methods: ``applicable`` (cheap, no work) and ``run``. The
registry keeps them in dependency order so the pipeline can run them in three passes
(DESIGN.md §3): cheap local analysis first, then modules that need a time or region, then
modules that need a specific UTC day.

``Hints`` is how the passes communicate. It exists because *time is an unknown* in
AeroLocate, unlike the reference Doppler implementations which take the UTC day as an input.
ENF, EXIF and celestial analysis produce time; Doppler, weather and thunder consume it.
Without an explicit channel between them, every module would have to re-derive the clock.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from ..context import RunContext
from ..evidence import Evidence, EvidenceKind, TimeWindow
from ..geo import BBox
from ..media import MediaBundle


@dataclass
class ShadowMark:
    """One measured object/shadow pair in an image, in pixels.

    ``(bx, by)`` is the object's base, ``(tx, ty)`` its top, ``(sx, sy)`` the tip of its
    shadow. Only the *ratio* of lengths and the shadow's image direction are used, so no
    camera calibration or absolute scale is needed — which is what makes shadow analysis
    practical on arbitrary photos.
    """

    bx: float
    by: float
    tx: float
    ty: float
    sx: float
    sy: float
    #: Azimuth in degrees of image "up" relative to true north, if known (a compass tag, or
    #: a user annotation). Without it the shadow gives only the sun's *elevation*, which
    #: still constrains latitude and time but not longitude.
    north_deg: float | None = None
    frame: str | None = None
    t_media: float | None = None


@dataclass
class Hints:
    """Cross-module context, accumulated as the passes run."""

    #: Candidate recording times, from EXIF, ENF, a livestream start, or the user.
    time_windows: list[TimeWindow] = field(default_factory=list)
    #: ``{iso2: log_prior}`` from regional cues, for pruning.
    regions: dict[str, float] = field(default_factory=dict)
    #: UTC days worth fetching ADS-B for, as ``YYYY-MM-DD``. Doppler refuses without one.
    utc_days: list[str] = field(default_factory=list)
    #: Search restriction, from the user or from a strong regional prior.
    bbox: BBox | None = None
    #: User-marked object/shadow pairs.
    shadow_marks: list[ShadowMark] = field(default_factory=list)
    #: Reference series for ENF matching (CSV or audio from a known grid and time).
    enf_ref: Path | None = None
    #: A location the user already believes, for scoring rather than searching. The cheapest
    #: possible check on media whose answer is suspected.
    known_point: tuple[float, float] | None = None
    #: User-supplied celestial measurements: ``illumination``, ``altitude_deg``,
    #: ``azimuth_deg``. Measuring these from a photograph needs a human eye, so they come in
    #: as input rather than being detected.
    celestial: dict[str, float] = field(default_factory=dict)
    #: Media time (s) that corresponds to ``utc_anchor``, when a clock is established.
    media_t0_utc: float | None = None
    #: ``(lat, lon, t)`` survivors of the first fusion, for pass-4 analyzers.
    #:
    #: Pass 4 exists because some evidence can only be evaluated at a *bounded* number of
    #: places — weather needs a network lookup per location, so it cannot be swept over a
    #: hundred thousand hypotheses. Those analyzers run after a first fusion and the pipeline
    #: then fuses again. See DECISIONS.md D9.
    candidates: list[tuple[float, float, float]] = field(default_factory=list)
    #: Free-form notes for the report.
    notes: list[str] = field(default_factory=list)

    def absorb(self, evidence: Sequence[Evidence]) -> None:
        """Pull time and region constraints out of finished evidence for the next pass."""
        for e in evidence:
            if e.skipped:
                continue
            for w in e.time_windows():
                self.time_windows.append(w)
            for code, lp in e.regions().items():
                self.regions[code] = max(self.regions.get(code, -1e9), lp)
        self.utc_days = sorted({d for w in self.time_windows for d in _days_spanned(w)})

    @property
    def best_window(self) -> TimeWindow | None:
        """The narrowest time window available — the most informative one."""
        live = [w for w in self.time_windows if w.span_s > 0]
        return min(live, key=lambda w: w.span_s) if live else None


def _days_spanned(w: TimeWindow, max_days: int = 3) -> list[str]:
    """UTC dates a time window touches.

    Capped: a window spanning a month must not expand into thirty 4 GB ADS-B downloads. A
    window that wide is not a usable time constraint for the Doppler module, and the module
    says so rather than quietly starting a week of downloads.
    """
    import datetime as dt

    if w.span_s > max_days * 86400:
        return []
    out = []
    t = w.start
    while t <= w.end + 1:
        out.append(dt.datetime.fromtimestamp(t, dt.UTC).strftime("%Y-%m-%d"))
        t += 86400
    out.append(dt.datetime.fromtimestamp(w.end, dt.UTC).strftime("%Y-%m-%d"))
    return sorted(set(out))


@runtime_checkable
class Analyzer(Protocol):
    """What every analyzer implements."""

    name: str
    tier: int
    #: Which pass this analyzer belongs to: 1 cheap/local, 2 needs time or region,
    #: 3 needs a specific UTC day and bulk data.
    pass_no: int

    def applicable(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> str | None:
        """``None`` if this analyzer can run; otherwise a one-line reason it cannot.

        Must be cheap — no decoding, no network. The reason string is shown to the user and
        recorded in the evidence, because "why did nothing come out of ENF?" is a question
        the tool should answer without a debugging session.
        """
        ...

    def run(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> list[Evidence]:
        """Do the analysis. May return several pieces of evidence, or an empty list."""
        ...


_REGISTRY: dict[str, Analyzer] = {}


def register(analyzer: Analyzer) -> Analyzer:
    _REGISTRY[analyzer.name] = analyzer
    return analyzer


def registry() -> dict[str, Analyzer]:
    """Every analyzer, ordered by pass then name. Imports the package to populate itself."""
    from . import load_all

    load_all()
    return dict(sorted(_REGISTRY.items(), key=lambda kv: (kv[1].pass_no, kv[0])))


def skipped(name: str, reason: str, tier: int = 1) -> Evidence:
    """A placeholder recording that an analyzer declined, and why."""
    return Evidence(
        analyzer=name,
        kind=EvidenceKind.NEGATIVE,
        summary=f"not run: {reason}",
        confidence=0.0,
        weight=0.0,
        skipped=reason,
        detail={"tier": tier},
    )
