"""The HTML report: verdict, map, evidence cards, figures.

One self-contained file written next to ``evidence.json``. Figures are embedded as data URIs
so the report can be moved or attached without losing them; the map is the one thing that
needs the network, and ``--no-map-tiles`` replaces it with the static scatter plot.

The report is written to be read by someone deciding whether to *believe* it, so the order is
deliberate: the responsible-use notice, then the verdict **with its caveat**, then what drove
the result, then the candidates, and only then the per-module detail. A reader who stops after
the first screen should come away with the right level of confidence.
"""

from __future__ import annotations

import base64
import datetime as dt
import html
import json
from pathlib import Path
from typing import Any

from ..context import RunContext
from ..responsible import NOTICE

CSS = """
:root {
  --bg:#14161a; --panel:#1b1e24; --panel2:#22262e; --line:#2f353f;
  --fg:#e6e9ef; --muted:#9aa3b2; --accent:#4fd1c5;
  --good:#68d391; --warn:#f6ad55; --bad:#fc8181;
}
* { box-sizing:border-box }
body { margin:0; background:var(--bg); color:var(--fg);
  font:15px/1.6 ui-sans-serif,-apple-system,"Segoe UI",Roboto,sans-serif; }
.wrap { max-width:1080px; margin:0 auto; padding:24px 16px 80px }
h1 { font-size:26px; margin:0 0 4px; letter-spacing:-.01em }
h2 { font-size:18px; margin:32px 0 12px; padding-bottom:6px; border-bottom:1px solid var(--line) }
h3 { font-size:15px; margin:18px 0 6px }
a { color:var(--accent) }
.sub { color:var(--muted); font-size:13px; margin-bottom:20px }
.notice { background:#2a1f12; border:1px solid #6b4a21; border-left:4px solid var(--warn);
  border-radius:8px; padding:14px 16px; margin:18px 0; }
.notice pre { margin:0; white-space:pre-wrap; font:13px/1.65 inherit; color:#f0d9b5 }
.verdict { display:flex; gap:16px; align-items:flex-start; background:var(--panel);
  border:1px solid var(--line); border-radius:10px; padding:18px; margin:16px 0 }
.badge { font-weight:700; font-size:13px; letter-spacing:.06em; text-transform:uppercase;
  padding:7px 12px; border-radius:999px; white-space:nowrap }
.b-located{ background:#19432c; color:var(--good); border:1px solid #2f6b47 }
.b-ambiguous{ background:#3d2f12; color:var(--warn); border:1px solid #6b5421 }
.b-no { background:#3d1d1d; color:var(--bad); border:1px solid #6b2f2f }
.caveat { color:var(--warn); font-size:13.5px; margin-top:8px }
table { width:100%; border-collapse:collapse; font-size:13.5px; margin:10px 0 }
th,td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--line) }
th { color:var(--muted); font-weight:600; font-size:12px; text-transform:uppercase; letter-spacing:.04em }
td.num { font-variant-numeric:tabular-nums }
tr:first-child td { background:#1d2a28 }
.card { background:var(--panel); border:1px solid var(--line); border-radius:10px;
  padding:14px 16px; margin:10px 0 }
.card.skip { opacity:.62 }
.card h3 { display:flex; gap:10px; align-items:center; margin:0 0 6px }
.tier { font-size:11px; color:var(--muted); border:1px solid var(--line);
  border-radius:4px; padding:1px 6px }
.meta { color:var(--muted); font-size:12.5px }
figure { margin:14px 0 }
figure img { width:100%; border-radius:8px; border:1px solid var(--line); display:block }
figcaption { color:var(--muted); font-size:12.5px; margin-top:6px }
#map { height:420px; border-radius:10px; border:1px solid var(--line) }
details { margin-top:8px }
summary { cursor:pointer; color:var(--muted); font-size:13px }
pre.json { background:var(--panel2); border:1px solid var(--line); border-radius:8px;
  padding:12px; overflow:auto; max-height:360px; font-size:12px; color:#c9d1dc }
.kv { display:grid; grid-template-columns:auto 1fr; gap:4px 14px; font-size:13.5px }
.kv dt { color:var(--muted) }
.kv dd { margin:0 }
.pill { display:inline-block; font-size:12px; padding:2px 8px; border-radius:999px;
  background:var(--panel2); border:1px solid var(--line); margin:2px 4px 2px 0 }
footer { color:var(--muted); font-size:12.5px; margin-top:40px;
  border-top:1px solid var(--line); padding-top:14px }
"""


def _embed(path: Path) -> str | None:
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def _esc(x: Any) -> str:
    return html.escape(str(x), quote=True)


def _iso(t: float) -> str:
    return dt.datetime.fromtimestamp(float(t), dt.UTC).strftime("%Y-%m-%d %H:%M:%S")


def write_report(result, ctx: RunContext, top: int = 10, map_tiles: bool = True) -> Path:
    """Render ``report.html`` for a finished run."""
    from . import plots

    out_dir = ctx.out_dir
    figs: dict[str, str] = {}

    # --- figures
    if result.fusion is not None and len(result.fusion.total):
        try:
            figs["contrib"] = _embed(
                plots.contribution_figure(result.fusion, out_dir / "figures" / "contribution.png")
            ) or ""
            figs["likelihood"] = _embed(
                plots.likelihood_figure(result.fusion, out_dir / "figures" / "candidates.png")
            ) or ""
        except Exception as exc:                               # noqa: BLE001
            ctx.log(f"  report: figure generation partly failed ({exc})")

    dop = next((e for e in result.evidence
                if e.analyzer == "doppler" and not e.skipped and e.detail.get("detections")), None)
    if dop is not None:
        try:
            from dopplertrack.audio import Spectrogram

            from ..cache import key_for

            sp_path = ctx.cache.path(
                "media", f"{result.bundle.info.digest}-{key_for('spec', 60.0, 300.0)}.npz"
            )
            if sp_path.exists():
                sp = Spectrogram.load(sp_path)
                figs["spec"] = _embed(
                    plots.spectrogram_figure(sp, dop.detail["detections"],
                                             out_dir / "figures" / "spectrogram.png")
                ) or ""
        except Exception as exc:                               # noqa: BLE001
            ctx.log(f"  report: spectrogram figure skipped ({exc})")

    data = result.to_dict(top)
    res = data["result"]
    vd = res["verdict"]
    name = str(vd.get("verdict", "insufficient evidence"))
    badge = {"located": "b-located", "ambiguous": "b-ambiguous"}.get(name, "b-no")
    cands = res.get("candidates", [])

    parts: list[str] = []
    A = parts.append
    A("<!doctype html><html lang='en'><head><meta charset='utf-8'>")
    A("<meta name='viewport' content='width=device-width,initial-scale=1'>")
    A("<title>AeroLocate report</title>")
    if map_tiles and cands:
        A("<link rel='stylesheet' href='https://unpkg.com/leaflet@1.9.4/dist/leaflet.css'>")
    A(f"<style>{CSS}</style></head><body><div class='wrap'>")

    A("<h1>AeroLocate report</h1>")
    src = result.bundle.source_url or result.bundle.info.path.name
    A(f"<div class='sub'>{_esc(src)} &middot; {_esc(result.bundle.info.kind)} &middot; "
      f"generated {_iso(dt.datetime.now(dt.UTC).timestamp())} UTC &middot; "
      f"{data['elapsed_s']:.1f} s</div>")

    A(f"<div class='notice'><pre>{_esc(NOTICE)}</pre></div>")

    # --- verdict
    A("<div class='verdict'>")
    A(f"<span class='badge {badge}'>{_esc(name)}</span><div>")
    if vd.get("p") is not None:
        A(f"<div><strong>p = {vd['p']:.3g}</strong> &mdash; the chance a wrong winner would "
          f"lead the best independent rival by the margin observed "
          f"({vd.get('gap', float('nan')):.2f} against a tail width of "
          f"{vd.get('tail_width', float('nan')):.2f}, fitted on the {vd.get('k')} best of "
          f"{vd.get('n_null')} rivals).</div>")
    A(f"<div class='caveat'>{_esc(vd.get('caveat', ''))}</div>")
    if res.get("explanation"):
        A(f"<div class='meta' style='margin-top:8px'>{_esc(res['explanation'])}</div>")
    A("</div></div>")

    if figs.get("contrib"):
        A(f"<figure><img src='{figs['contrib']}' alt='module contributions'>"
          "<figcaption>What each module contributed to the top candidate. A small p-value "
          "resting on one module is a far weaker claim than the same p-value supported by "
          "several independent physical channels.</figcaption></figure>")

    # --- search-space reduction
    region = res.get("credible_region_km2")
    per = res.get("credible_region_km2_per_analyzer") or {}
    if region is not None and per:
        A("<h2>Did combining the evidence narrow anything down?</h2>")
        A("<table><tr><th>evidence</th><th>95% credible region</th></tr>")
        for k, v in sorted(per.items(), key=lambda kv: -(kv[1] or 0)):
            if v is None:
                continue
            A(f"<tr><td>{_esc(k)} alone</td><td class='num'>{v:,.0f} km&sup2;</td></tr>")
        A(f"<tr><td><strong>all evidence fused</strong></td>"
          f"<td class='num'><strong>{region:,.0f} km&sup2;</strong></td></tr></table>")
        A("<div class='meta'>Measured, not claimed: the highest-posterior-density region "
          "holding 95% of the probability mass, for each module alone and for the fusion.</div>")

    # --- candidates
    if cands:
        A("<h2>Ranked candidates</h2>")
        A("<table><tr><th>#</th><th>latitude</th><th>longitude</th><th>score</th>"
          "<th>time (UTC)</th><th>driven by</th></tr>")
        for row in cands:
            contrib = ", ".join(f"{k} {v:+.2f}" for k, v in (row.get("contributions") or {}).items())
            tstr = _iso(row["t"]) if row.get("t") else "&mdash;"
            A(f"<tr><td class='num'>{row['rank']}</td>"
              f"<td class='num'>{row['lat']:.5f}</td><td class='num'>{row['lon']:.5f}</td>"
              f"<td class='num'>{row['score']:.3f}</td><td class='num'>{tstr}</td>"
              f"<td class='meta'>{_esc(contrib)}</td></tr>")
        A("</table>")
        if res.get("used_fallback_grid"):
            A("<div class='caveat'>No analyzer could generate a point hypothesis, so these "
              "rows are grid cells. Read the top row as the centre of a broad region, not as "
              "a position.</div>")

        if map_tiles:
            A("<h2>Map</h2><div id='map'></div>")
        elif figs.get("likelihood"):
            A("<h2>Candidates</h2>")
            A(f"<figure><img src='{figs['likelihood']}' alt='candidate scatter'></figure>")

    # --- spectrogram
    if figs.get("spec"):
        A("<h2>Spectrogram</h2>")
        A(f"<figure><img src='{figs['spec']}' alt='spectrogram'>"
          "<figcaption>The whitened low band with each detected Doppler curve drawn over it. "
          "These tones are normally inaudible; solid lines are high-confidence fits, dashed "
          "lines lower. Check the claim here rather than taking it on trust."
          "</figcaption></figure>")

    # --- evidence cards
    A("<h2>Evidence</h2>")
    for e in sorted(result.evidence, key=lambda x: (bool(x.skipped), x.analyzer)):
        cls = "card skip" if e.skipped else "card"
        A(f"<div class='{cls}'><h3>{_esc(e.analyzer)}"
          f"<span class='tier'>tier {_tier(e)}</span>"
          f"<span class='tier'>{_esc(e.kind)}</span>")
        if not e.skipped:
            A(f"<span class='tier'>confidence {e.confidence:.2f}</span>")
        A("</h3>")
        A(f"<div>{_esc(e.summary)}</div>")
        if e.detail:
            A("<details><summary>detail</summary>"
              f"<pre class='json'>{_esc(json.dumps(_safe(e.detail), indent=1)[:20000])}</pre></details>")
        A("</div>")

    # --- what ran
    an = data["analyzers"]
    A("<h2>Run</h2><dl class='kv'>")
    A(f"<dt>ran</dt><dd>{''.join(f'<span class=pill>{_esc(x)}</span>' for x in an['ran']) or '&mdash;'}</dd>")
    if an["skipped"]:
        A("<dt>declined</dt><dd>"
          + "".join(f"<span class=pill>{_esc(k)}</span>" for k in an["skipped"]) + "</dd>")
    if an["failed"]:
        A("<dt>failed</dt><dd>"
          + "".join(f"<span class=pill>{_esc(k)}: {_esc(v)}</span>" for k, v in an["failed"].items())
          + "</dd>")
    if data["hints"]["utc_days"]:
        A(f"<dt>UTC day(s)</dt><dd>{_esc(', '.join(data['hints']['utc_days']))}</dd>")
    A(f"<dt>hypotheses</dt><dd class='num'>{res.get('hypotheses', 0):,}</dd>")
    A("</dl>")
    if an["timings_s"]:
        A("<table><tr><th>analyzer</th><th>seconds</th></tr>")
        for k, v in sorted(an["timings_s"].items(), key=lambda kv: -kv[1]):
            A(f"<tr><td>{_esc(k)}</td><td class='num'>{v:.2f}</td></tr>")
        A("</table>")
    A("<details><summary>fusion weights (hand-set priors, not learned)</summary>"
      f"<pre class='json'>{_esc(json.dumps(an['weights'], indent=1))}</pre></details>")

    A("<footer>AeroLocate &middot; a result is an inference, not a fact. "
      "Every search returns a winner, including a search over a region that cannot contain "
      "the answer &mdash; read the verdict and its caveat before believing a location. "
      "No media left this machine.</footer>")
    A("</div>")

    if map_tiles and cands:
        pts = [[c["lat"], c["lon"], c["score"], c["rank"]] for c in cands]
        A("<script src='https://unpkg.com/leaflet@1.9.4/dist/leaflet.js'></script>")
        A("<script>")
        A(f"const PTS={json.dumps(pts)};")
        A("""
const map = L.map('map');
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom:19, attribution:'&copy; OpenStreetMap contributors'}).addTo(map);
const lo = Math.min(...PTS.map(p=>p[2])), hi = Math.max(...PTS.map(p=>p[2]));
PTS.forEach(([la,ln,sc,rank]) => {
  const f = hi>lo ? (sc-lo)/(hi-lo) : 1;
  L.circleMarker([la,ln], {
    radius: 5 + 9*f,
    color: rank===1 ? '#ff6b6b' : '#4fd1c5',
    weight: rank===1 ? 3 : 1.5,
    fillOpacity: 0.15 + 0.5*f
  }).addTo(map).bindPopup(
    `<b>rank ${rank}</b><br>${la.toFixed(5)}, ${ln.toFixed(5)}<br>score ${sc.toFixed(3)}`
  );
});
map.fitBounds(PTS.map(p=>[p[0],p[1]]), {padding:[40,40], maxZoom:13});
""")
        A("</script>")
    A("</body></html>")

    path = out_dir / "report.html"
    path.write_text("".join(parts), encoding="utf-8")
    return path


def _tier(e) -> int:
    """The analyzer's tier, taken from the registry rather than guessed from its name.

    The evidence object itself does not carry a tier (it describes a *finding*, not the
    module), and `skipped()` only puts one in `detail` for declines — so the registry is the
    single source of truth.
    """
    from ..analyzers.base import registry

    an = registry().get(e.analyzer)
    if an is not None:
        return int(an.tier)
    return int(e.detail.get("tier", 3) or 3)


def _safe(obj: Any) -> Any:
    from ..evidence import _jsonsafe

    return _jsonsafe(obj)
