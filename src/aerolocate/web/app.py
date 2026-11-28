"""The web interface: FastAPI with server-rendered HTML and vanilla JS. No build step.

Chosen over Streamlit or Gradio because the two interactions that matter most here are things
neither does well: **clicking points on an image** to mark an object, its top and its shadow
tip, and **panning a map with evidence overlays**. Leaflet and a few dozen lines of JS handle
both directly, and the Docker image needs no npm.

Safety properties, which are not incidental:

* Binds to ``127.0.0.1``. A non-loopback bind is refused without an explicit acknowledgement
  flag, because this tool reads media and infers where people were.
* Uploaded media is written to a temporary directory under the output folder and **never
  sent anywhere**. The same guarantee as the CLI, for the same reason.
* ``--no-map-tiles`` suppresses the OpenStreetMap requests, which are the one thing the
  browser fetches that reveals the search area.
* The responsible-use notice is on the page, unsuppressible, above the upload control.
"""

from __future__ import annotations

import datetime as dt
import json
import queue
import shutil
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Module level, not inside `create_app`. With `from __future__ import annotations` every
# annotation is a string, and FastAPI resolves an endpoint's forward references against the
# *module* namespace — so an `UploadFile` imported inside the factory fails to resolve and
# pydantic raises "is not fully defined" at request time rather than at import.
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from ..responsible import NOTICE


@dataclass
class Job:
    id: str
    name: str
    status: str = "queued"          # queued | running | done | failed
    lines: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    out_dir: Path | None = None
    created: float = field(default_factory=lambda: dt.datetime.now(dt.UTC).timestamp())
    _q: queue.Queue = field(default_factory=queue.Queue, repr=False)

    def log(self, msg: str) -> None:
        self.lines.append(msg)
        self._q.put(msg)


JOBS: dict[str, Job] = {}
#: Uploads larger than this are refused. An hour of 4 kHz audio is a few MB; a multi-gigabyte
#: upload is a mistake or an attack, not a use case.
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024


def _settings(out_dir: str, map_tiles: bool, allow_bulk: bool) -> dict:
    return {"out_dir": Path(out_dir), "map_tiles": map_tiles, "allow_bulk": allow_bulk}


def create_app(out_dir: str = "out/web", map_tiles: bool = True, allow_bulk: bool = False):
    cfg = _settings(out_dir, map_tiles, allow_bulk)
    cfg["out_dir"].mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="AeroLocate", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return INDEX_HTML.replace("__NOTICE__", NOTICE).replace(
            "__MAPTILES__", "true" if cfg["map_tiles"] else "false"
        )

    @app.post("/api/analyze")
    async def analyze(
        # `File(None)` and `Form("")` are required, not decorative: an optional upload
        # declared as a bare `UploadFile | None = None` alongside form fields makes FastAPI
        # reject the whole request with 422 instead of treating it as absent.
        file: UploadFile | None = File(None),
        url: str = Form(""),
        day: str = Form(""),
        utc: str = Form(""),
        bbox: str = Form(""),
        shadow: str = Form(""),
        enf_ref: UploadFile | None = File(None),
        moon_illum: str = Form(""),
        moon_altaz: str = Form(""),
        only: str = Form(""),
        skip: str = Form(""),
        detector: str = Form(""),
        allow_bulk: str = Form(""),
    ) -> JSONResponse:
        job_id = uuid.uuid4().hex[:12]
        work = cfg["out_dir"] / job_id
        work.mkdir(parents=True, exist_ok=True)

        source: str
        if url.strip():
            source = url.strip()
            name = source
        elif file is not None and file.filename:
            dest = work / "input" / Path(file.filename).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            size = 0
            with dest.open("wb") as fh:
                while chunk := await file.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        shutil.rmtree(work, ignore_errors=True)
                        raise HTTPException(413, "the upload exceeds the 2 GB limit")
                    fh.write(chunk)
            source = str(dest)
            name = dest.name
        else:
            raise HTTPException(400, "give a file or a URL")

        ref_path = None
        if enf_ref is not None and enf_ref.filename:
            ref_path = work / "input" / Path(enf_ref.filename).name
            ref_path.parent.mkdir(parents=True, exist_ok=True)
            ref_path.write_bytes(await enf_ref.read())

        job = Job(job_id, name, out_dir=work)
        JOBS[job_id] = job
        opts = {
            "day": [d.strip() for d in day.split(",") if d.strip()],
            "utc": utc.strip() or None,
            "bbox": [float(x) for x in bbox.replace(",", " ").split()] if bbox.strip() else None,
            "shadow": [s.strip() for s in shadow.splitlines() if s.strip()],
            "enf_ref": str(ref_path) if ref_path else None,
            "moon_illum": float(moon_illum) if moon_illum.strip() else None,
            "moon_altaz": moon_altaz.strip() or None,
            "only": [s.strip() for s in only.split(",") if s.strip()],
            "skip": [s.strip() for s in skip.split(",") if s.strip()],
            "detector": detector.strip() or None,
            "allow_bulk": bool(allow_bulk) or cfg["allow_bulk"],
        }
        threading.Thread(target=_run_job, args=(job, source, opts), daemon=True).start()
        return JSONResponse({"job": job_id})

    @app.get("/api/jobs/{job_id}")
    def job_state(job_id: str) -> JSONResponse:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return JSONResponse({
            "id": job.id, "name": job.name, "status": job.status,
            "error": job.error, "lines": job.lines[-400:], "result": job.result,
            "report": f"/report/{job.id}" if job.status == "done" else None,
        })

    @app.get("/api/jobs/{job_id}/events")
    def job_events(job_id: str) -> StreamingResponse:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")

        def stream():
            # replay what already happened, so a late subscriber sees the whole run
            for line in list(job.lines):
                yield f"data: {json.dumps({'line': line})}\n\n"
            while True:
                if job.status in ("done", "failed") and job._q.empty():
                    yield f"data: {json.dumps({'status': job.status})}\n\n"
                    return
                try:
                    line = job._q.get(timeout=1.0)
                    yield f"data: {json.dumps({'line': line})}\n\n"
                except queue.Empty:
                    yield ": keep-alive\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    @app.get("/report/{job_id}", response_class=HTMLResponse)
    def report(job_id: str) -> str:
        job = JOBS.get(job_id)
        if job is None or job.out_dir is None:
            raise HTTPException(404, "no such job")
        path = job.out_dir / "report.html"
        if not path.exists():
            raise HTTPException(404, "no report was produced for this job")
        return path.read_text(encoding="utf-8")

    @app.get("/api/analyzers")
    def analyzers() -> JSONResponse:
        from ..analyzers.base import registry

        return JSONResponse([
            {"name": n, "tier": a.tier, "pass": a.pass_no} for n, a in registry().items()
        ])

    return app


def _run_job(job: Job, source: str, opts: dict) -> None:
    from types import SimpleNamespace

    from .. import pipeline
    from ..cli import _hints
    from ..context import RunContext

    job.status = "running"
    try:
        ctx = RunContext.create(
            out_dir=job.out_dir,
            offline=False,
            log=job.log,
            only=opts["only"] or None,
            skip=opts["skip"] or None,
            allow_bulk=bool(opts["allow_bulk"]),
        )
        args = SimpleNamespace(
            day=opts["day"], utc=opts["utc"], bbox=opts["bbox"], shadow=opts["shadow"],
            enf_ref=opts["enf_ref"], point=None, moon_illum=opts["moon_illum"],
            moon_altaz=opts["moon_altaz"],
        )
        if opts["detector"]:
            from ..analyzers import doppler as dop_mod

            dop_mod.ANALYZER.config.detector = opts["detector"]
        res = pipeline.run(source, ctx, hints=_hints(args), top=12)
        job.result = res.to_dict(12)
        job.status = "done"
        job.log("done")
    except Exception as exc:                                   # noqa: BLE001
        job.error = f"{type(exc).__name__}: {exc}"
        job.status = "failed"
        job.log(f"FAILED: {job.error}")


def serve(host: str = "127.0.0.1", port: int = 8077, out_dir: str = "out/web",
          map_tiles: bool = True, allow_bulk: bool = False,
          acknowledge_risk: bool = False) -> None:
    import uvicorn

    if host not in ("127.0.0.1", "localhost", "::1") and not acknowledge_risk:
        raise SystemExit(
            f"refusing to bind to {host}. This interface analyses media and infers where "
            "people were; exposing it on a network makes that capability available to anyone "
            "who can reach the port. Use 127.0.0.1, or put it behind your own authenticated "
            "proxy and pass acknowledge_risk=True in code if you really mean it."
        )
    app = create_app(out_dir=out_dir, map_tiles=map_tiles, allow_bulk=allow_bulk)
    print(f"AeroLocate web interface on http://{host}:{port}")
    print(f"  output under {Path(out_dir).resolve()}")
    print("  uploaded media stays on this machine")
    if not map_tiles:
        print("  map tiles disabled; the map is replaced by a static plot in the report")
    uvicorn.run(app, host=host, port=port, log_level="warning")


def _tmpdir() -> Path:
    return Path(tempfile.mkdtemp(prefix="aerolocate-"))


INDEX_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AeroLocate</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
:root{--bg:#14161a;--panel:#1b1e24;--panel2:#22262e;--line:#2f353f;--fg:#e6e9ef;
 --muted:#9aa3b2;--accent:#4fd1c5;--good:#68d391;--warn:#f6ad55;--bad:#fc8181}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
 font:15px/1.55 ui-sans-serif,-apple-system,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1100px;margin:0 auto;padding:22px 16px 70px}
h1{font-size:25px;margin:0 0 2px;letter-spacing:-.01em}
h2{font-size:17px;margin:26px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);font-size:13px;margin-bottom:16px}
.notice{background:#2a1f12;border:1px solid #6b4a21;border-left:4px solid var(--warn);
 border-radius:8px;padding:12px 14px;margin:14px 0}
.notice pre{margin:0;white-space:pre-wrap;font:12.5px/1.6 inherit;color:#f0d9b5}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px;margin:12px 0}
label{display:block;font-size:12px;color:var(--muted);text-transform:uppercase;
 letter-spacing:.05em;margin:12px 0 4px}
input[type=text],input[type=number],textarea,select,input[type=file]{width:100%;
 background:var(--panel2);color:var(--fg);border:1px solid var(--line);border-radius:7px;
 padding:9px 10px;font:14px inherit}
textarea{min-height:64px;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12.5px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:0 16px}
@media(max-width:760px){.grid{grid-template-columns:1fr}}
button{background:var(--accent);color:#08201e;border:0;border-radius:8px;padding:11px 20px;
 font:600 15px inherit;cursor:pointer;margin-top:16px}
button:disabled{opacity:.5;cursor:default}
button.ghost{background:transparent;color:var(--accent);border:1px solid var(--line)}
#log{background:#0e1013;border:1px solid var(--line);border-radius:8px;padding:10px 12px;
 font:12px/1.5 ui-monospace,Menlo,Consolas,monospace;max-height:280px;overflow:auto;
 white-space:pre-wrap;color:#b9c2cf}
.badge{display:inline-block;font:700 12px inherit;letter-spacing:.06em;text-transform:uppercase;
 padding:6px 11px;border-radius:999px}
.b-located{background:#19432c;color:var(--good);border:1px solid #2f6b47}
.b-ambiguous{background:#3d2f12;color:var(--warn);border:1px solid #6b5421}
.b-no{background:#3d1d1d;color:var(--bad);border:1px solid #6b2f2f}
.caveat{color:var(--warn);font-size:13px;margin-top:8px}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th,td{text-align:left;padding:7px 9px;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-size:11.5px;text-transform:uppercase;letter-spacing:.04em}
td.num{font-variant-numeric:tabular-nums}
#map{height:380px;border-radius:9px;border:1px solid var(--line);margin-top:10px}
#canvasWrap{position:relative;display:none;margin-top:10px}
#shot{max-width:100%;border-radius:9px;border:1px solid var(--line);display:block}
#overlay{position:absolute;left:0;top:0;cursor:crosshair}
.hint{color:var(--muted);font-size:12.5px;margin-top:6px}
.hidden{display:none}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
details summary{cursor:pointer;color:var(--muted);font-size:13px}
</style></head><body><div class="wrap">
<h1>AeroLocate</h1>
<div class="sub">Geolocation and chronolocation from physical signals in the media itself.
Nothing you upload leaves this machine.</div>
<div class="notice"><pre>__NOTICE__</pre></div>

<form id="form" class="panel">
  <div class="grid">
    <div>
      <label>Media file</label>
      <input type="file" id="file" name="file"
             accept="audio/*,video/*,image/*,.wav,.flac,.mp4,.mov,.mkv,.webm,.jpg,.png">
      <div class="hint">Audio, video or an image. Up to 2 GB.</div>
      <label>…or a URL</label>
      <input type="text" id="url" name="url" placeholder="https://…">
      <div class="hint">Downloaded with yt-dlp. An archived livestream's start time gives a clock.</div>
    </div>
    <div>
      <label>Candidate UTC day(s)</label>
      <input type="text" id="day" name="day" placeholder="2026-09-08">
      <div class="hint">Doppler and thunder need one. Comma-separated for several.</div>
      <label>Search box — south, north, west, east</label>
      <input type="text" id="bbox" name="bbox" placeholder="24 50 -125 -66">
      <label>ENF reference (optional)</label>
      <input type="file" id="enf_ref" name="enf_ref" accept=".csv,.txt,audio/*">
      <div class="hint">CSV of unix_time,frequency, or audio from a known grid and time.
      Without one, ENF gives only a 50/60 Hz regional prior.</div>
    </div>
  </div>

  <details style="margin-top:14px"><summary>More options</summary>
    <div class="grid">
      <div>
        <label>Exact UTC of media time zero</label>
        <input type="text" id="utc" name="utc" placeholder="2026-09-08T20:00:00Z">
        <label>Flyover detector</label>
        <select id="detector" name="detector">
          <option value="">dopplertrack (default, validated)</option>
          <option value="matched">matched filter (faster, cross-check)</option>
          <option value="both">both, merged</option>
        </select>
        <label>Measured lunar illuminated fraction</label>
        <input type="number" id="moon_illum" name="moon_illum" step="0.01" min="0" max="1">
      </div>
      <div>
        <label>Only these analyzers</label>
        <input type="text" id="only" name="only" placeholder="enf,shadow">
        <label>Skip these analyzers</label>
        <input type="text" id="skip" name="skip" placeholder="weather">
        <label>Lunar altitude[,azimuth] in degrees</label>
        <input type="text" id="moon_altaz" name="moon_altaz" placeholder="32.5,118">
        <label class="row" style="text-transform:none;letter-spacing:0;font-size:13.5px;color:var(--fg)">
          <input type="checkbox" id="allow_bulk" name="allow_bulk" style="width:auto">
          Permit multi-GB downloads (one ADS-B day ≈ 4 GB)
        </label>
      </div>
    </div>
  </details>

  <h2>Mark a shadow</h2>
  <div class="hint">Load an image, then click three times per object: its <b>base</b>, its
  <b>top</b>, then the <b>tip of its shadow</b>. The length ratio gives the sun's elevation —
  no camera calibration needed. This is far more reliable than the automatic detector.</div>
  <div class="row" style="margin-top:8px">
    <button type="button" class="ghost" id="loadShot">Load image for marking</button>
    <button type="button" class="ghost" id="undoMark">Undo last point</button>
    <button type="button" class="ghost" id="clearMarks">Clear</button>
  </div>
  <div id="canvasWrap"><img id="shot"><canvas id="overlay"></canvas></div>
  <label>Shadow marks (one per line: bx,by,tx,ty,sx,sy[,north])</label>
  <textarea id="shadow" name="shadow" placeholder="520,610,520,430,688,655"></textarea>
  <div class="hint">Add a seventh number — the compass azimuth of image “up” — to get the sun's
  azimuth too, which constrains longitude as well as latitude.</div>

  <button type="submit" id="go">Analyse</button>
</form>

<div id="progress" class="panel hidden">
  <h2 style="margin-top:0">Progress</h2>
  <div id="log"></div>
</div>

<div id="results" class="panel hidden">
  <h2 style="margin-top:0">Result</h2>
  <div id="verdict"></div>
  <div id="narrowing"></div>
  <div id="table"></div>
  <div id="map" class="hidden"></div>
  <div style="margin-top:14px"><a id="reportLink" href="#" target="_blank">Open the full report →</a></div>
</div>

<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const MAPTILES = __MAPTILES__;
const $ = (id) => document.getElementById(id);
let marks = [], pending = [], map = null, layer = null;

// ---- shadow marking: three clicks per object (base, top, shadow tip)
$('loadShot').onclick = () => {
  const f = $('file').files[0];
  if (!f) { alert('Choose a media file first. For a video, export a frame and load that.'); return; }
  if (!f.type.startsWith('image/')) {
    alert('Marking works on an image. For a video, run the analysis first — the report shows the sampled frames — then load one here.');
    return;
  }
  const img = $('shot'), url = URL.createObjectURL(f);
  img.onload = () => {
    const c = $('overlay');
    c.width = img.clientWidth; c.height = img.clientHeight;
    c.style.width = img.clientWidth + 'px'; c.style.height = img.clientHeight + 'px';
    $('canvasWrap').style.display = 'block';
    draw();
  };
  img.src = url;
};

$('overlay').onclick = (ev) => {
  const r = ev.currentTarget.getBoundingClientRect();
  const img = $('shot');
  // report coordinates in the image's own pixels, not the displayed ones
  const sx = img.naturalWidth / img.clientWidth, sy = img.naturalHeight / img.clientHeight;
  pending.push([Math.round((ev.clientX - r.left) * sx), Math.round((ev.clientY - r.top) * sy)]);
  if (pending.length === 3) { marks.push(pending.flat()); pending = []; sync(); }
  draw();
};
$('undoMark').onclick = () => {
  if (pending.length) pending.pop();
  else if (marks.length) marks.pop();
  sync(); draw();
};
$('clearMarks').onclick = () => { marks = []; pending = []; sync(); draw(); };
function sync() { $('shadow').value = marks.map(m => m.join(',')).join('\n'); }

function draw() {
  const c = $('overlay'), img = $('shot');
  if (!c.width) return;
  const g = c.getContext('2d');
  g.clearRect(0, 0, c.width, c.height);
  const sx = c.width / img.naturalWidth, sy = c.height / img.naturalHeight;
  const P = (p) => [p[0] * sx, p[1] * sy];
  const seg = (a, b, col) => { g.strokeStyle = col; g.lineWidth = 2.5; g.beginPath();
    g.moveTo(...P(a)); g.lineTo(...P(b)); g.stroke(); };
  const dot = (p, col) => { g.fillStyle = col; g.beginPath();
    g.arc(...P(p), 5, 0, 7); g.fill(); };
  marks.forEach((m, i) => {
    const b = [m[0], m[1]], t = [m[2], m[3]], s = [m[4], m[5]];
    seg(b, t, '#4fd1c5'); seg(b, s, '#f6ad55');
    dot(b, '#fff'); dot(t, '#4fd1c5'); dot(s, '#f6ad55');
    g.fillStyle = '#fff'; g.font = '13px sans-serif';
    g.fillText(String(i + 1), P(b)[0] + 8, P(b)[1] - 8);
  });
  pending.forEach((p, i) => dot(p, ['#fff', '#4fd1c5', '#f6ad55'][i]));
}

// ---- submit and follow progress over SSE
$('form').onsubmit = async (ev) => {
  ev.preventDefault();
  const fd = new FormData();
  const f = $('file').files[0]; if (f) fd.append('file', f);
  const r = $('enf_ref').files[0]; if (r) fd.append('enf_ref', r);
  for (const k of ['url','day','utc','bbox','shadow','moon_illum','moon_altaz','only','skip','detector'])
    fd.append(k, $(k).value);
  fd.append('allow_bulk', $('allow_bulk').checked ? '1' : '');
  if (!f && !$('url').value.trim()) { alert('Give a file or a URL.'); return; }

  $('go').disabled = true; $('go').textContent = 'Analysing…';
  $('progress').classList.remove('hidden'); $('log').textContent = '';
  $('results').classList.add('hidden');

  let res;
  try {
    res = await fetch('/api/analyze', {method:'POST', body:fd});
    if (!res.ok) throw new Error(await res.text());
  } catch (e) { alert('Could not start: ' + e.message); reset(); return; }
  const {job} = await res.json();

  const es = new EventSource(`/api/jobs/${job}/events`);
  es.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.line !== undefined) {
      $('log').textContent += d.line + '\n';
      $('log').scrollTop = $('log').scrollHeight;
    }
    if (d.status) { es.close(); finish(job); }
  };
  es.onerror = () => { es.close(); finish(job); };
};

function reset() { $('go').disabled = false; $('go').textContent = 'Analyse'; }

async function finish(job) {
  reset();
  const st = await (await fetch(`/api/jobs/${job}`)).json();
  if (st.status === 'failed') { $('log').textContent += '\n' + (st.error || 'failed') + '\n'; return; }
  const r = st.result && st.result.result;
  if (!r) return;
  $('results').classList.remove('hidden');
  $('reportLink').href = st.report || '#';

  const v = r.verdict || {};
  const cls = {located:'b-located', ambiguous:'b-ambiguous'}[v.verdict] || 'b-no';
  $('verdict').innerHTML =
    `<span class="badge ${cls}">${v.verdict || 'insufficient evidence'}</span>` +
    (v.p != null ? ` &nbsp;<strong>p = ${Number(v.p).toPrecision(3)}</strong>` : '') +
    `<div class="caveat">${v.caveat || ''}</div>` +
    (r.explanation ? `<div class="hint" style="margin-top:6px">${r.explanation}</div>` : '');

  const per = r.credible_region_km2_per_analyzer || {};
  const fusedArea = r.credible_region_km2;
  if (fusedArea != null && Object.keys(per).length) {
    let h = '<h2>Did combining the evidence narrow anything down?</h2><table>' +
            '<tr><th>evidence</th><th>95% credible region</th></tr>';
    Object.entries(per).sort((a,b)=>(b[1]||0)-(a[1]||0)).forEach(([k,x]) => {
      if (x != null) h += `<tr><td>${k} alone</td><td class="num">${Math.round(x).toLocaleString()} km²</td></tr>`;
    });
    h += `<tr><td><strong>all evidence fused</strong></td><td class="num"><strong>${Math.round(fusedArea).toLocaleString()} km²</strong></td></tr></table>`;
    $('narrowing').innerHTML = h;
  } else { $('narrowing').innerHTML = ''; }

  const cands = r.candidates || [];
  if (cands.length) {
    let h = '<h2>Ranked candidates</h2><table><tr><th>#</th><th>latitude</th><th>longitude</th>' +
            '<th>score</th><th>driven by</th></tr>';
    cands.forEach(c => {
      const con = Object.entries(c.contributions || {}).map(([k,x]) => `${k} ${x>=0?'+':''}${x.toFixed(2)}`).join(', ');
      h += `<tr><td class="num">${c.rank}</td><td class="num">${c.lat.toFixed(5)}</td>` +
           `<td class="num">${c.lon.toFixed(5)}</td><td class="num">${c.score.toFixed(3)}</td>` +
           `<td class="hint">${con}</td></tr>`;
    });
    h += '</table>';
    if (r.used_fallback_grid)
      h += '<div class="caveat">No analyzer could propose a point, so these are grid cells — ' +
           'read the top row as the centre of a broad region, not a position.</div>';
    $('table').innerHTML = h;

    if (MAPTILES) {
      $('map').classList.remove('hidden');
      if (!map) {
        map = L.map('map');
        L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
          {maxZoom:19, attribution:'&copy; OpenStreetMap contributors'}).addTo(map);
      }
      if (layer) map.removeLayer(layer);
      layer = L.layerGroup().addTo(map);
      const sc = cands.map(c=>c.score), lo = Math.min(...sc), hi = Math.max(...sc);
      cands.forEach(c => {
        const f = hi>lo ? (c.score-lo)/(hi-lo) : 1;
        L.circleMarker([c.lat,c.lon], {radius:5+9*f,
          color: c.rank===1 ? '#ff6b6b' : '#4fd1c5',
          weight: c.rank===1 ? 3 : 1.5, fillOpacity:0.15+0.5*f})
         .bindPopup(`<b>rank ${c.rank}</b><br>${c.lat.toFixed(5)}, ${c.lon.toFixed(5)}<br>score ${c.score.toFixed(3)}`)
         .addTo(layer);
      });
      map.fitBounds(cands.map(c=>[c.lat,c.lon]), {padding:[30,30], maxZoom:13});
      setTimeout(()=>map.invalidateSize(), 60);
    }
  } else {
    $('table').innerHTML = '<div class="hint">No candidate locations were produced. ' +
      'Open the full report to see why each module declined.</div>';
  }
}
</script>
</div></body></html>
"""
