"""The AeroLocate command line.

``aerolocate run INPUT`` is the whole tool: it probes the input, decides which analyzers
apply, runs them in dependency order, fuses the evidence and writes a report. Everything else
is a way of inspecting one stage.

The responsible-use notice prints on every command that analyses media. There is no flag to
suppress it, and adding one would defeat its purpose.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path

from . import __version__ as VERSION

# --------------------------------------------------------------------------------- helpers


def _ctx(args):
    from .context import RunContext

    return RunContext.create(
        out_dir=getattr(args, "out", None) or "out",
        cache_dir=getattr(args, "cache_dir", None),
        offline=getattr(args, "offline", False),
        workers=getattr(args, "workers", None),
        only=getattr(args, "only", None),
        skip=getattr(args, "skip", None),
        allow_bulk=getattr(args, "allow_bulk_download", False),
    )


def _banner(stream=sys.stderr) -> None:
    from .responsible import banner

    print(banner(), file=stream)
    print(file=stream)


def _parse_shadow(spec: str):
    from .analyzers.base import ShadowMark

    bits = [float(x) for x in spec.replace(";", ",").split(",") if x.strip()]
    if len(bits) not in (6, 7):
        raise argparse.ArgumentTypeError(
            "--shadow takes bx,by,tx,ty,sx,sy (object base, object top, shadow tip in pixels) "
            "and optionally a seventh value: the azimuth of image-up relative to true north"
        )
    north = bits[6] if len(bits) == 7 else None
    return ShadowMark(*bits[:6], north_deg=north)


def _hints(args):
    from .analyzers.base import Hints
    from .evidence import TimeWindow
    from .pipeline import bbox_from_args

    h = Hints()
    h.bbox = bbox_from_args(getattr(args, "bbox", None))
    for day in getattr(args, "day", None) or []:
        d0 = dt.datetime.fromisoformat(day).replace(tzinfo=dt.UTC).timestamp()
        h.time_windows.append(TimeWindow(d0, d0 + 86400.0, label=f"user:{day}"))
    if getattr(args, "utc", None):
        t = dt.datetime.fromisoformat(args.utc.replace("Z", "+00:00"))
        if t.tzinfo is None:
            t = t.replace(tzinfo=dt.UTC)
        h.media_t0_utc = t.timestamp()
        h.time_windows.append(
            TimeWindow(t.timestamp() - 60, t.timestamp() + 60, label="user:utc")
        )
    for spec in getattr(args, "shadow", None) or []:
        h.shadow_marks.append(_parse_shadow(spec))
    if getattr(args, "enf_ref", None):
        h.enf_ref = Path(args.enf_ref)
    if getattr(args, "point", None):
        h.known_point = (float(args.point[0]), float(args.point[1]))
    if getattr(args, "moon_illum", None) is not None:
        h.celestial["illumination"] = float(args.moon_illum)
    if getattr(args, "moon_altaz", None):
        bits = [float(x) for x in str(args.moon_altaz).split(",")]
        h.celestial["altitude_deg"] = bits[0]
        if len(bits) > 1:
            h.celestial["azimuth_deg"] = bits[1]
    h.absorb([])
    return h


# ---------------------------------------------------------------------------- subcommands


def cmd_run(args) -> int:
    from . import pipeline

    _banner()
    ctx = _ctx(args)
    if args.detector:
        os.environ["AEROLOCATE_DOPPLER_DETECTOR"] = args.detector
        from .analyzers import doppler as dop_mod

        dop_mod.ANALYZER.config.detector = args.detector
    res = pipeline.run(
        args.input, ctx, hints=_hints(args),
        frame_every_s=args.frame_interval, grid_km=args.grid_km, top=args.top,
        write_html=not args.no_html,
    )
    _print_summary(res, args.top)
    if args.json:
        print(json.dumps(res.to_dict(args.top), indent=1, default=str))
    return 0 if res.fusion is not None else 2


def _print_summary(res, top: int) -> None:
    out = sys.stdout
    print(file=out)
    if res.fusion is None:
        print("VERDICT: insufficient evidence — no analyzer produced a usable constraint.", file=out)
        skipped = {e.analyzer: e.skipped for e in res.evidence if e.skipped}
        if skipped:
            print("\nWhy each module declined:", file=out)
            for k, v in sorted(skipped.items()):
                print(f"  {k:16s} {v}", file=out)
        return
    f = res.fusion
    print(f"VERDICT: {f.verdict.verdict}"
          + (f"  (p = {f.verdict.p:.3g})" if f.verdict.p == f.verdict.p else ""), file=out)
    print(f"  {f.verdict.caveat()}", file=out)
    print(file=out)
    rows = f.top(top)
    if rows:
        print(f"{'#':>3}  {'latitude':>11}  {'longitude':>12}  {'score':>8}  driven by", file=out)
        for r in rows:
            contrib = ", ".join(f"{k} {v:+.2f}" for k, v in (r.get("contributions") or {}).items())
            print(f"{r['rank']:>3}  {r['lat']:>11.5f}  {r['lon']:>12.5f}  "
                  f"{r['score']:>8.3f}  {contrib}", file=out)
    print(file=out)
    print(f"  {f.explain()}", file=out)
    for n in f.notes:
        print(f"  note: {n}", file=out)
    print(f"\n  report: {res.bundle.ctx.out_dir / 'report.html'}", file=out)


def cmd_doctor(args) -> int:
    from .cache import human_bytes
    from .context import RunContext
    from .data import grid_freq

    ctx = RunContext.create(out_dir=getattr(args, "out", None) or "out")
    print(f"AeroLocate {VERSION}")
    print(f"  python           {sys.version.split()[0]}")

    def check(label, fn):
        try:
            print(f"  {label:16s} {fn()}")
        except Exception as exc:                               # noqa: BLE001
            print(f"  {label:16s} MISSING ({type(exc).__name__}: {exc})")

    check("ffmpeg", lambda: __import__("aerolocate.media", fromlist=["x"]).ffmpeg_path())
    print(f"  {'ffprobe':16s} "
          + (str(__import__('aerolocate.media', fromlist=['x']).ffprobe_path() or 'MISSING — stream metadata will be incomplete')))
    for mod in ("numpy", "scipy", "cv2", "polars", "pandas", "soundfile", "matplotlib",
                "dopplertrack", "fastapi"):
        check(mod, lambda m=mod: __import__(m).__version__ if hasattr(__import__(m), "__version__") else "ok")
    print("\noptional:")
    for mod, why in (("numba", "JIT for hot loops"), ("skyfield", "moon/planet ephemeris"),
                     ("pytesseract", "OCR regional cues"), ("h5py", "GOES GLM lightning"),
                     ("eccodes", "GFS winds aloft")):
        try:
            __import__(mod)
            print(f"  {mod:16s} present   ({why})")
        except ImportError:
            print(f"  {mod:16s} absent    ({why})")
    print(f"  {'tesseract':16s} "
          + ("present" if shutil.which("tesseract") else "absent") + "   (OCR binary)")
    print(f"  {'solve-field':16s} "
          + ("present" if shutil.which("solve-field") else "absent") + "   (astrometry.net plate solving)")
    print(f"  {'yt-dlp':16s} "
          + ("present" if shutil.which("yt-dlp") else "absent") + "   (URL inputs)")

    print("\nENF reference sources (free, no key):")
    for g in grid_freq.describe():
        print(f"  {g['label']:38s} {g['nominal_hz']:.0f} Hz, {g['resolution_s']:g} s resolution")
    print(f"  note: {grid_freq.NO_FREE_SOURCE_NOTE}")

    print(f"\ncache: {ctx.cache.root}")
    total = 0
    for ns, (n, nb) in ctx.cache.usage().items():
        total += nb
        if n:
            print(f"  {ns:10s} {n:>6} files  {human_bytes(nb):>10}")
    print(f"  {'total':10s} {'':>6}        {human_bytes(total):>10}")

    print("\nanalyzers:")
    from .analyzers.base import registry

    for name, an in registry().items():
        print(f"  {name:18s} tier {an.tier}  pass {an.pass_no}")
    return 0


def cmd_cache(args) -> int:
    from .cache import human_bytes
    from .context import RunContext

    ctx = RunContext.create(out_dir="out", cache_dir=args.cache_dir)
    if args.clear:
        freed = ctx.cache.clear(None if args.clear == "all" else args.clear)
        print(f"freed {human_bytes(freed)} from {args.clear}")
        return 0
    total = 0
    for ns, (n, nb) in ctx.cache.usage().items():
        total += nb
        print(f"  {ns:10s} {n:>6} files  {human_bytes(nb):>10}")
    print(f"  {'total':10s} {'':>6}        {human_bytes(total):>10}")
    print(f"\nlocation: {ctx.cache.root}")
    return 0


def cmd_synth(args) -> int:
    import numpy as np
    import soundfile as sf

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.kind == "doppler":
        from .synth.doppler_synth import case

        c = case(seed=args.seed, duration_s=args.duration, noise_db=args.noise_db,
                 n_passes=args.passes)
        sf.write(out / "synthetic_doppler.wav", c["audio"], c["sr"], subtype="FLOAT")
        truth = {k: v for k, v in c.items() if k != "audio"}
        (out / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
        print(f"wrote {out / 'synthetic_doppler.wav'} ({c['duration_s']:.0f} s) and truth.json")
        for p in c["passes"]:
            print(f"  pass: f0={p['f0']:.1f} Hz  v={p['v']:.1f} m/s  "
                  f"d={p['d']:.0f} m  t_cpa={p['t_cpa']:.1f} s")
    else:
        from .synth.enf_synth import case

        c = case(duration_s=args.duration, nominal=args.nominal, snr_db=args.noise_db,
                 seed=args.seed)
        sf.write(out / "synthetic_enf.wav", c["audio"], c["sr"], subtype="FLOAT")
        ref = np.column_stack([c["reference_t"], c["reference_f"]])
        np.savetxt(out / "enf_reference.csv", ref, delimiter=",",
                   header="unix_time,frequency_hz", comments="")
        (out / "truth.json").write_text(
            json.dumps({"true_start_unix": c["true_start_unix"], "nominal": c["nominal"],
                        "duration_s": c["duration_s"], "snr_db": c["snr_db"]}, indent=1),
            encoding="utf-8",
        )
        print(f"wrote {out / 'synthetic_enf.wav'}, enf_reference.csv and truth.json")
        print(f"  true start: {c['true_start_unix']:.1f} unix "
              f"({dt.datetime.fromtimestamp(c['true_start_unix'], dt.UTC):%Y-%m-%d %H:%M:%S} UTC)")
        print(f"  verify with: aerolocate enf extract {out / 'synthetic_enf.wav'} "
              f"--ref {out / 'enf_reference.csv'}")
    return 0


def cmd_enf(args) -> int:
    import numpy as np

    from .analyzers import enf as E
    from .media import ENF_SR, load_audio

    _banner()
    x, sr = load_audio(args.input, sr=ENF_SR)
    nominal, conf, detail = E.identify_nominal(x, sr)
    print(f"nominal frequency: {nominal:.0f} Hz (confidence {conf:.2f})")
    print(f"  50 Hz harmonic SNR {detail['harmonic_snr_db_50']}  total {detail['total_50']:.1f} dB")
    print(f"  60 Hz harmonic SNR {detail['harmonic_snr_db_60']}  total {detail['total_60']:.1f} dB")
    s = E.extract_from_audio(x, sr, nominal)
    print(f"extracted {len(s.f)} samples, {s.coverage:.0%} usable, "
          f"sigma {s.std_mhz:.1f} mHz, harmonics {s.harmonics_used}")
    if np.isfinite(s.disagreement_hz):
        print(f"  estimator disagreement {s.disagreement_hz * 1000:.1f} mHz "
              + ("(acceptable)" if s.disagreement_hz <= E.MAX_ESTIMATOR_DISAGREE_HZ
                 else "(TOO HIGH — something else is in the band)"))
    if args.ref:
        ref = E.load_reference(args.ref)
        if ref is None:
            print(f"could not read the reference {args.ref}")
            return 1
        q_t, q_f = s.detrended()
        m = E.match_series(q_t, q_f, ref[0], ref[1] - np.mean(ref[1]))
        if m is None:
            print("no overlap between the recording and the reference")
            return 1
        print(f"match: r = {m.r:.4f}, p = {m.p:.3g}, {m.n_overlap} samples at "
              f"{m.resolution_s:g} s resolution")
        print(f"  media time 0 = {m.offset_s:.2f} unix "
              f"({dt.datetime.fromtimestamp(m.offset_s, dt.UTC):%Y-%m-%d %H:%M:%S} UTC)")
        print(f"  achievable precision is about the reference resolution ({m.resolution_s:g} s); "
              "the sub-sample peak position is not meaningful beyond that")
    if args.out:
        import numpy as np

        t, f = s.detrended()
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(args.out, np.column_stack([t, f + nominal]), delimiter=",",
                   header="seconds_into_recording,frequency_hz", comments="")
        print(f"wrote {args.out}")
    return 0


def cmd_detect(args) -> int:
    from dopplertrack.audio import compute_spectrogram

    from .analyzers import flyover as FL
    from .media import DOPPLER_SR, load_audio

    _banner()
    x, sr = load_audio(args.input, sr=DOPPLER_SR)
    print(f"{len(x) / sr / 60:.1f} min of audio at {sr} Hz")
    sp = compute_spectrogram(x, sr, nperseg=8192, hop_s=0.25, fmin=40, fmax=450,
                             whiten_window_s=600)
    if args.detector == "matched":
        dets = FL.detect_matched(sp, args.f_lo * 0.8, min(args.f_hi * 2, 440.0), log=print)
    else:
        from dopplertrack.tracks import detect_events

        fits = detect_events(sp, args.f_lo, args.f_hi, harmonics=2, top=args.top)
        mask = FL.burst_mask(sp)
        dets = []
        for ef in fits:
            d = FL.Detection(t_cpa=ef.t_cpa, f0=ef.f0, v=ef.v, d=ef.d, z=ef.score,
                             refined=True, detector="dopplertrack")
            d.burst = FL.burst_fraction(mask, sp.t, d.t_cpa)
            d.rms_hz, d.points = FL._ridge_residual(sp, ef, 340.3)
            d.kind = FL.classify(d)
            d.confidence = FL.confidence(d)
            dets.append(d)
    print(f"\n{'time':>8} {'f0':>7} {'speed':>7} {'CPA':>8} {'tau':>6} {'score':>7} "
          f"{'resid':>7}  kind      confidence  burst")
    for d in dets[: args.top]:
        rel = d.rms_hz / max(d.f_main, 1e-9) * 100 if d.rms_hz == d.rms_hz else float("nan")
        print(f"{d.t_cpa:8.1f} {d.f0:7.1f} {d.v:7.1f} {d.d:8.0f} {d.tau:6.1f} {d.z:7.2f} "
              f"{rel:6.2f}%  {d.kind:9s} {d.confidence:10s}  {d.burst:.2f}")
    if args.out:
        Path(args.out).write_text(
            json.dumps([d.to_dict() for d in dets], indent=1), encoding="utf-8"
        )
        print(f"\nwrote {args.out}")
    print("\nA 'close' source is a road vehicle, person or machine passing within 150 m or "
          "below 30 m/s. Those make the same curves and are not usable for geolocation.")
    return 0


def cmd_shadow(args) -> int:
    from .analyzers import shadow as S

    _banner()
    marks = [_parse_shadow(s) for s in args.shadow]
    meas = [S.measure_from_mark(m, mode=args.mode) for m in marks]
    for i, m in enumerate(meas, 1):
        print(f"mark {i}: solar elevation {m.elevation_deg:.2f}° ± {m.sigma_elev_deg:.2f}°"
              + (f", sun azimuth {m.azimuth_deg:.1f}°" if m.azimuth_deg is not None else
                 " (no north reference supplied, so no azimuth)"))
        print(f"        shadow is {1 / max(m.ratio_h_over_l, 1e-9):.2f}x the object's height")
    if args.mode == "image":
        print("\nNote: image-length ratios are being treated as world-length ratios, which "
              "assumes a roughly level camera and the pair near the frame centre. The sigma "
              "above is inflated to cover the projective bias; measure in metres off a "
              "satellite view with --mode world for the accurate path.")
    if args.point and args.day:
        wins = S.chronolocate(meas, args.point[0], args.point[1], args.day)
        print(f"\nAt {args.point[0]:.5f}, {args.point[1]:.5f} this is consistent with:")
        for w in wins:
            print(f"  {dt.datetime.fromtimestamp(w.start, dt.UTC):%Y-%m-%d %H:%M} .. "
                  f"{dt.datetime.fromtimestamp(w.end, dt.UTC):%H:%M} UTC")
        if not wins:
            print("  no time of day on those dates gives this solar elevation")
    elif args.day:
        print("\nWithout --point this constrains a circle of constant solar elevation per "
              "instant; pass --point LAT LON to turn it into a time window instead.")
    return 0


def cmd_fuse(args) -> int:
    print("Re-fusing from a saved evidence.json is not supported: the discriminative modules "
          "(shadow, weather, thunder) score hypotheses through live functions that cannot be "
          "serialised. Re-run `aerolocate run` — the expensive stages (spectrogram, ADS-B "
          "index, archive lookups) are all cached, so a re-run is cheap.", file=sys.stderr)
    return 1


def cmd_web(args) -> int:
    _banner()
    from .web.app import serve

    serve(host=args.host, port=args.port, out_dir=args.out, map_tiles=not args.no_map_tiles,
          allow_bulk=args.allow_bulk_download)
    return 0


# -------------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aerolocate",
        description="Geolocate and chronolocate media from physical signals: aircraft Doppler "
                    "curves, mains hum, shadows, thunder and the sky.",
        epilog="Responsible use: your own media, consenting subjects, public challenges or "
               "authorised work only. A result is an inference, not a fact.",
    )
    p.add_argument("--version", action="version", version=f"aerolocate {VERSION}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--out", default="out", help="output directory (default: out)")
        sp.add_argument("--cache-dir", default=None, help="override the cache location")
        sp.add_argument("--offline", action="store_true",
                        help="forbid every network request; modules that need one decline")
        sp.add_argument("--workers", type=int, default=None, help="process-pool size")

    # --- run
    r = sub.add_parser("run", help="run every applicable analyzer and fuse the evidence")
    r.add_argument("input", help="image, video, audio file, or a URL")
    common(r)
    r.add_argument("--day", action="append", metavar="YYYY-MM-DD",
                   help="candidate UTC day; repeatable. Doppler and thunder need one")
    r.add_argument("--utc", metavar="ISO8601",
                   help="UTC time of media time zero, if you know it exactly")
    r.add_argument("--bbox", nargs=4, type=float, metavar=("SOUTH", "NORTH", "WEST", "EAST"),
                   help="restrict the search area")
    r.add_argument("--point", nargs=2, type=float, metavar=("LAT", "LON"),
                   help="a location you already suspect; scored instead of searched where possible")
    r.add_argument("--shadow", action="append", metavar="bx,by,tx,ty,sx,sy[,north]",
                   help="a marked object/shadow pair in pixels; repeatable")
    r.add_argument("--enf-ref", metavar="FILE",
                   help="ENF reference: a CSV of unix_time,frequency or audio from a known grid/time")
    r.add_argument("--moon-illum", type=float, metavar="F",
                   help="measured lunar illuminated fraction, 0..1 (a date constraint)")
    r.add_argument("--moon-altaz", metavar="ALT[,AZ]",
                   help="measured lunar altitude and optionally azimuth, degrees")
    r.add_argument("--only", action="append", metavar="NAME", help="run only these analyzers")
    r.add_argument("--skip", action="append", metavar="NAME", help="skip these analyzers")
    r.add_argument("--detector", choices=("dopplertrack", "matched", "both"), default=None,
                   help="which flyover detector to use (default: dopplertrack)")
    r.add_argument("--allow-bulk-download", action="store_true",
                   help="permit multi-GB downloads (one ADS-B day is about 4 GB streamed)")
    r.add_argument("--frame-interval", type=float, default=10.0,
                   help="seconds between sampled video frames (default: 10)")
    r.add_argument("--grid-km", type=float, default=50.0,
                   help="fallback hypothesis grid spacing when nothing proposes a point")
    r.add_argument("--top", type=int, default=10, help="candidates to report")
    r.add_argument("--json", action="store_true", help="also print the full result as JSON")
    r.add_argument("--no-html", action="store_true", help="skip the HTML report")
    r.set_defaults(func=cmd_run)

    # --- doctor
    d = sub.add_parser("doctor", help="report what is installed, reachable and cached")
    d.add_argument("--out", default="out", help=argparse.SUPPRESS)
    d.set_defaults(func=cmd_doctor)

    # --- cache
    ca = sub.add_parser("cache", help="inspect or clear the cache")
    ca.add_argument("--cache-dir", default=None)
    ca.add_argument("--clear", metavar="NAMESPACE|all",
                    help="delete a cache namespace (media, adsb, dem, gfs, glm, enf, weather) or all")
    ca.set_defaults(func=cmd_cache)

    # --- synth
    sy = sub.add_parser("synth", help="generate synthetic test data with a known answer")
    sy.add_argument("kind", choices=("doppler", "enf"))
    sy.add_argument("--out", default="out/synth")
    sy.add_argument("--seed", type=int, default=0)
    sy.add_argument("--duration", type=float, default=420.0, help="seconds")
    sy.add_argument("--noise-db", type=float, default=-6.0,
                    help="signal-to-noise in dB (doppler: -6 is realistic; enf: +10)")
    sy.add_argument("--passes", type=int, default=2, help="doppler only: number of flyovers")
    sy.add_argument("--nominal", type=float, default=50.0, help="enf only: 50 or 60")
    sy.set_defaults(func=cmd_synth)

    # --- enf
    e = sub.add_parser("enf", help="extract and match the electrical network frequency")
    e.add_argument("action", choices=("extract",))
    e.add_argument("input")
    e.add_argument("--ref", help="reference series: CSV of unix_time,frequency, or audio")
    e.add_argument("--out", help="write the extracted series to this CSV")
    e.set_defaults(func=cmd_enf)

    # --- detect
    de = sub.add_parser("detect", help="find aircraft Doppler curves in a recording (no flight data)")
    de.add_argument("input")
    de.add_argument("--detector", choices=("dopplertrack", "matched"), default="dopplertrack")
    de.add_argument("--f-lo", type=float, default=60.0)
    de.add_argument("--f-hi", type=float, default=300.0)
    de.add_argument("--top", type=int, default=15)
    de.add_argument("--out", help="write detections as JSON")
    de.set_defaults(func=cmd_detect)

    # --- shadow
    sh = sub.add_parser("shadow", help="reduce marked object/shadow pairs to solar angles")
    sh.add_argument("--shadow", action="append", required=True,
                    metavar="bx,by,tx,ty,sx,sy[,north]")
    sh.add_argument("--mode", choices=("image", "world"), default="image",
                    help="'world' if the numbers are metres from a satellite view")
    sh.add_argument("--point", nargs=2, type=float, metavar=("LAT", "LON"))
    sh.add_argument("--day", action="append", metavar="YYYY-MM-DD")
    sh.set_defaults(func=cmd_shadow)

    # --- fuse
    fu = sub.add_parser("fuse", help="(not supported — see the message)")
    fu.add_argument("evidence", nargs="?")
    fu.set_defaults(func=cmd_fuse)

    # --- web
    w = sub.add_parser("web", help="start the web interface")
    w.add_argument("--host", default="127.0.0.1",
                   help="bind address; a non-loopback value needs --i-understand-the-risk")
    w.add_argument("--port", type=int, default=8077)
    w.add_argument("--out", default="out/web")
    w.add_argument("--no-map-tiles", action="store_true",
                   help="do not request OpenStreetMap tiles (keeps the search area local)")
    w.add_argument("--allow-bulk-download", action="store_true")
    w.set_defaults(func=cmd_web)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except Exception as exc:                                   # noqa: BLE001
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        if os.environ.get("AEROLOCATE_TRACEBACK"):
            raise
        print("set AEROLOCATE_TRACEBACK=1 for a traceback", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
