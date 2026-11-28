"""The one-command pipeline: probe, run the passes in order, fuse, judge, report.

Four passes, because evidence has a dependency order (DESIGN.md §3):

1. **Cheap and local.** EXIF, ENF, OCR cues, reverberation. No network, no time needed.
   These produce the *time* and *region* hints everything else consumes.
2. **Needs a time or a region.** Shadow, celestial, visible aircraft.
3. **Needs a specific UTC day and bulk data.** Doppler, thunder.
4. **Needs candidates.** Weather, which can only be evaluated at a bounded number of places
   because each costs a network lookup — so it runs after a first fusion and the pipeline
   fuses again (DECISIONS.md D9).

An analyzer that raises is recorded as failed and the run continues. A crash in the OCR cue
must not lose a good Doppler fix, and a tool that aborts the whole analysis because one of ten
modules hit an edge case is not usable on real media.
"""

from __future__ import annotations

import datetime as dt
import time
import traceback
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .analyzers.base import Hints, registry
from .context import RunContext
from .evidence import Evidence, EvidenceKind, dump_evidence
from .fusion import DEFAULT_WEIGHTS, FusionResult, fuse
from .geo import BBox
from .media import MediaBundle
from .responsible import SHORT

#: Candidates handed to pass-4 analyzers. Enough for a weather lookup to be meaningful,
#: few enough to be one or two batched requests.
PASS4_CANDIDATES = 80


@dataclass
class RunResult:
    bundle: MediaBundle
    evidence: list[Evidence]
    fusion: FusionResult | None
    hints: Hints
    timings: dict[str, float] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    elapsed_s: float = 0.0

    @property
    def verdict_name(self) -> str:
        if self.fusion is None:
            return "insufficient evidence"
        return self.fusion.verdict.verdict

    def to_dict(self, top: int = 10) -> dict[str, Any]:
        return {
            "responsible_use": SHORT,
            "media": self.bundle.info.to_dict(),
            "source_url": self.bundle.source_url,
            "result": self.fusion.to_dict(top) if self.fusion else {
                "verdict": {"verdict": "insufficient evidence",
                            "caveat": "no analyzer produced usable evidence"},
                "candidates": [],
            },
            "hints": {
                "utc_days": self.hints.utc_days,
                "time_windows": [
                    {"start": w.start, "end": w.end, "label": w.label, "p": w.p}
                    for w in self.hints.time_windows
                ],
                "regions": self.hints.regions,
                "bbox": self.hints.bbox.as_tuple() if self.hints.bbox else None,
            },
            "analyzers": {
                "ran": sorted({e.analyzer for e in self.evidence if not e.skipped}),
                "skipped": {
                    e.analyzer: e.skipped for e in self.evidence if e.skipped
                },
                "failed": self.failures,
                "timings_s": {k: round(v, 2) for k, v in self.timings.items()},
                "weights": DEFAULT_WEIGHTS,
            },
            "elapsed_s": round(self.elapsed_s, 2),
        }


def run(
    source: str | Path,
    ctx: RunContext,
    hints: Hints | None = None,
    frame_every_s: float = 10.0,
    grid_km: float = 50.0,
    top: int = 10,
    write_json: bool = True,
    write_html: bool = True,
) -> RunResult:
    """Analyse one input end to end."""
    t_start = time.time()
    hints = hints or Hints()
    ctx.log(f"opening {source}")
    bundle = MediaBundle.open(source, ctx, frame_every_s=frame_every_s)
    info = bundle.info
    ctx.log(
        f"  {info.kind}"
        + (f", {info.duration_s:.0f} s" if info.duration_s else "")
        + (f", {info.width}x{info.height}" if info.width else "")
        + (f", audio {info.audio_sr} Hz" if info.has_audio else ", no audio")
    )
    if info.likely_silent_track:
        ctx.log(
            "  warning: the audio track looks silent (very low bitrate) — acoustic modules "
            "will find nothing"
        )

    # a livestream's start time is the one clock an archived stream hands us for free
    rel = bundle.url_meta.get("release_timestamp")
    if rel and hints.media_t0_utc is None:
        hints.media_t0_utc = float(rel)
        from .evidence import TimeWindow

        dur = info.duration_s or 3600.0
        hints.time_windows.append(
            TimeWindow(float(rel) - 600, float(rel) + dur + 600, label="stream:release_timestamp")
        )
        hints.notes.append(
            "the clock comes from the stream's release_timestamp, which is an upstream-reported "
            "value and can be minutes off; it is used as a hint, not as truth"
        )
        ctx.log(f"  clock hint from the stream: media t=0 is {_iso(rel)} UTC")

    all_ev: list[Evidence] = []
    timings: dict[str, float] = {}
    failures: dict[str, str] = {}
    analyzers = registry()

    for pass_no in (1, 2, 3):
        batch = [a for a in analyzers.values() if a.pass_no == pass_no]
        if not batch:
            continue
        ctx.log(f"pass {pass_no}: {', '.join(a.name for a in batch)}")
        for an in batch:
            if not ctx.wants(an.name):
                ctx.log(f"  {an.name}: skipped by request")
                continue
            all_ev.extend(_run_one(an, bundle, ctx, hints, timings, failures))
        hints.absorb(all_ev)
        if pass_no == 1:
            _report_hints(ctx, hints)

    # --- first fusion
    fused = _fuse(all_ev, hints, grid_km, ctx)

    # --- pass 4: analyzers that can only score a bounded set of candidates
    pass4 = [a for a in analyzers.values() if a.pass_no >= 4 and ctx.wants(a.name)]
    if pass4 and fused is not None and len(fused.total):
        hints.candidates = _top_candidates(fused, PASS4_CANDIDATES)
        ctx.log(
            f"pass 4: {', '.join(a.name for a in pass4)} "
            f"(on {len(hints.candidates)} surviving candidates)"
        )
        before = len(all_ev)
        for an in pass4:
            all_ev.extend(_run_one(an, bundle, ctx, hints, timings, failures))
        if len(all_ev) > before and any(not e.skipped for e in all_ev[before:]):
            hints.absorb(all_ev)
            ctx.log("re-fusing with pass-4 evidence")
            fused = _fuse(all_ev, hints, grid_km, ctx)
    elif pass4:
        for an in pass4:
            from .analyzers.base import skipped as _skipped

            all_ev.append(
                _skipped(an.name, "no candidates survived the earlier passes", an.tier)
            )

    res = RunResult(bundle, all_ev, fused, hints, timings, failures, time.time() - t_start)

    if write_json:
        p = dump_evidence(all_ev, ctx.artifact("evidence.json"), extra=res.to_dict(top))
        ctx.log(f"wrote {p}")
    if write_html:
        try:
            from .report.html import write_report

            p = write_report(res, ctx, top=top)
            ctx.log(f"wrote {p}")
        except Exception as exc:                               # noqa: BLE001
            ctx.log(f"report generation failed: {type(exc).__name__}: {exc}")
    return res


def _run_one(an, bundle, ctx, hints, timings, failures) -> list[Evidence]:
    from .analyzers.base import skipped as _skipped

    t0 = time.time()
    try:
        reason = an.applicable(bundle, ctx, hints)
        if reason:
            ctx.log(f"  {an.name}: {reason}")
            return [_skipped(an.name, reason, an.tier)]
        out = list(an.run(bundle, ctx, hints) or [])
        timings[an.name] = time.time() - t0
        for e in out:
            if e.skipped:
                ctx.log(f"  {an.name}: {e.skipped}")
            else:
                ctx.log(f"  {an.name}: {e.summary}")
        return out
    except KeyboardInterrupt:
        raise
    except Exception as exc:                                   # noqa: BLE001
        timings[an.name] = time.time() - t0
        failures[an.name] = f"{type(exc).__name__}: {exc}"
        ctx.log(f"  {an.name}: FAILED — {type(exc).__name__}: {exc}")
        (ctx.out_dir / "errors.log").open("a", encoding="utf-8").write(
            f"\n=== {an.name} ===\n{traceback.format_exc()}\n"
        )
        return [
            Evidence(
                analyzer=an.name, kind=EvidenceKind.NEGATIVE,
                summary=f"the analyzer failed: {type(exc).__name__}: {exc}",
                confidence=0.0, weight=0.0,
                skipped=f"crashed: {type(exc).__name__}",
                detail={"traceback_in": "errors.log"},
            )
        ]


def _fuse(evidence: Sequence[Evidence], hints: Hints, grid_km: float, ctx: RunContext):
    live = [e for e in evidence if not e.skipped and e.kind != EvidenceKind.NEGATIVE]
    if not live:
        ctx.log("fusion: no usable evidence")
        return None
    t0 = time.time()
    # the hint windows define the hypothesis space (a --day, a --utc, a livestream start);
    # they are not evidence and score nothing
    out = fuse(live, box=hints.bbox, grid_km=grid_km, time_windows=hints.time_windows)
    ctx.log(
        f"fusion: {len(out.total):,} hypotheses in {time.time() - t0:.1f} s — {out.verdict}"
    )
    ctx.log(f"  {out.explain()}")
    for note in out.notes:
        ctx.log(f"  note: {note}")
    return out


def _top_candidates(fused: FusionResult, n: int) -> list[tuple[float, float, float]]:
    """Distinct top candidates for pass 4, thinned so they are not all one peak."""
    from .verdict import thin_by_distance

    keep = thin_by_distance(fused.lat, fused.lon, fused.total, min_km=10.0, max_keep=n)
    return [
        (float(fused.lat[i]), float(fused.lon[i]), float(fused.t[i])) for i in keep[:n]
    ]


def _report_hints(ctx: RunContext, hints: Hints) -> None:
    if hints.utc_days:
        ctx.log(f"  clock: candidate UTC day(s) {', '.join(hints.utc_days)}")
    elif hints.time_windows:
        w = hints.best_window
        if w:
            ctx.log(
                f"  clock: narrowest window {_iso(w.start)} .. {_iso(w.end)} "
                f"({w.span_s / 3600:.1f} h) — too wide to name a UTC day"
            )
    else:
        ctx.log(
            "  clock: unknown. Doppler and thunder both need a UTC day and will decline; "
            "supply --day to enable them"
        )
    if hints.regions:
        top = sorted(hints.regions.items(), key=lambda kv: -kv[1])[:6]
        ctx.log(f"  region prior favours {', '.join(c for c, _ in top)}")


def _iso(t: float) -> str:
    return dt.datetime.fromtimestamp(float(t), dt.UTC).strftime("%Y-%m-%d %H:%M:%S")


def bbox_from_args(values: Sequence[float] | None) -> BBox | None:
    if not values:
        return None
    if len(values) != 4:
        raise ValueError("--bbox takes four numbers: SOUTH NORTH WEST EAST")
    return BBox(*(float(v) for v in values))
