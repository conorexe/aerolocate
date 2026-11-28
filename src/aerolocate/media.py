"""Input handling: probe, decode audio, extract frames, fetch URLs.

Everything that touches ``ffmpeg`` lives here, so the rest of the codebase never shells out.
A system ``ffmpeg`` is preferred when present; otherwise the binary shipped by
``imageio-ffmpeg`` is used, which removes the single commonest install failure for a tool
like this (DESIGN.md §8).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .cache import Cache, file_digest, key_for
from .context import RunContext

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp", ".heic", ".heif", ".dng"}
AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aiff"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mts", ".ts", ".flv", ".wmv"}

#: Sample rate for the Doppler band. 4 kHz is what both reference implementations use: the
#: propeller blade-pass fundamental and its usable harmonics live below 450 Hz, and
#: decimating this far makes a high-resolution STFT over hours of audio affordable.
DOPPLER_SR = 4000
#: ENF needs the 3rd harmonic of 60 Hz (180 Hz) plus headroom, and benefits from a rate that
#: is an exact multiple of both mains frequencies to keep bin alignment clean.
ENF_SR = 1200


class MediaError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def ffmpeg_path() -> str:
    """Path to an ``ffmpeg`` binary, preferring one on PATH."""
    for name in ("ffmpeg", "ffmpeg.exe"):
        p = shutil.which(name)
        if p:
            return p
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001
        raise MediaError(
            "no ffmpeg found: install ffmpeg, or `uv sync` to get the bundled imageio-ffmpeg"
        ) from exc


@lru_cache(maxsize=1)
def ffprobe_path() -> str | None:
    """``ffprobe``, if available. ``imageio-ffmpeg`` ships only ``ffmpeg``, so this can be
    ``None``; callers fall back to parsing ``ffmpeg -i`` output."""
    for name in ("ffprobe", "ffprobe.exe"):
        p = shutil.which(name)
        if p:
            return p
    return None


def _run(cmd: list[str], timeout: float = 600.0) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)


@dataclass
class MediaInfo:
    path: Path
    digest: str
    kind: str                      # "image" | "video" | "audio"
    duration_s: float | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    has_audio: bool = False
    audio_sr: int | None = None
    audio_channels: int | None = None
    audio_bitrate: int | None = None
    streams: list[dict[str, Any]] = field(default_factory=list)
    container_tags: dict[str, Any] = field(default_factory=dict)

    @property
    def likely_silent_track(self) -> bool:
        """Many archived webcam streams carry a silent audio track; an Opus bitrate near
        3.6 kbit/s gives it away before anything is decoded. This is doppler-locate's
        observation, and it saves downloading and analysing hours of nothing."""
        return bool(self.has_audio and self.audio_bitrate and self.audio_bitrate < 6000)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "digest": self.digest,
            "kind": self.kind,
            "duration_s": self.duration_s,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "has_audio": self.has_audio,
            "audio_sr": self.audio_sr,
            "audio_channels": self.audio_channels,
            "audio_bitrate": self.audio_bitrate,
            "likely_silent_track": self.likely_silent_track,
            "container_tags": self.container_tags,
        }


def guess_kind(path: Path) -> str:
    s = path.suffix.lower()
    if s in IMAGE_SUFFIXES:
        return "image"
    if s in AUDIO_SUFFIXES:
        return "audio"
    if s in VIDEO_SUFFIXES:
        return "video"
    return "video"          # let ffprobe decide; video is the most general container


def probe(path: str | Path, ctx: RunContext | None = None) -> MediaInfo:
    """Identify an input and read its stream metadata."""
    p = Path(path)
    if not p.exists():
        raise MediaError(f"no such file: {p}")
    digest = file_digest(p)
    kind = guess_kind(p)

    if kind == "image":
        try:
            from PIL import Image

            with Image.open(p) as im:
                return MediaInfo(p, digest, "image", width=im.width, height=im.height)
        except Exception:                                  # noqa: BLE001
            return MediaInfo(p, digest, "image")

    fp = ffprobe_path()
    if fp is None:
        info = MediaInfo(p, digest, kind)
        if ctx:
            ctx.log("  note: ffprobe not on PATH; stream metadata will be incomplete")
        return info

    res = _run([fp, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(p)])
    if res.returncode != 0:
        raise MediaError(f"ffprobe failed on {p.name}: {res.stderr.decode(errors='replace')[:400]}")
    data = json.loads(res.stdout or b"{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})
    vid = next((s for s in streams if s.get("codec_type") == "video"), None)
    aud = next((s for s in streams if s.get("codec_type") == "audio"), None)

    # a single-frame "video" stream in a still-image container is an image
    if vid is not None and aud is None:
        nb = vid.get("nb_frames")
        if (nb in ("1", 1)) or vid.get("codec_name") in ("mjpeg", "png", "webp", "bmp"):
            if float(fmt.get("duration", 0) or 0) <= 0.1:
                kind = "image"

    duration = float(fmt.get("duration")) if fmt.get("duration") else None
    fps = None
    if vid and vid.get("avg_frame_rate") and "/" in str(vid["avg_frame_rate"]):
        num, den = (float(x) for x in str(vid["avg_frame_rate"]).split("/"))
        fps = num / den if den else None
    if kind != "image":
        kind = "video" if vid is not None else "audio"

    return MediaInfo(
        path=p,
        digest=digest,
        kind=kind,
        duration_s=duration,
        width=int(vid["width"]) if vid and vid.get("width") else None,
        height=int(vid["height"]) if vid and vid.get("height") else None,
        fps=fps,
        has_audio=aud is not None,
        audio_sr=int(aud["sample_rate"]) if aud and aud.get("sample_rate") else None,
        audio_channels=int(aud["channels"]) if aud and aud.get("channels") else None,
        audio_bitrate=int(aud["bit_rate"]) if aud and aud.get("bit_rate") else None,
        streams=streams,
        container_tags=dict(fmt.get("tags") or {}),
    )


# --------------------------------------------------------------------------------- decoding


def load_audio(
    path: str | Path,
    sr: int = DOPPLER_SR,
    start_s: float = 0.0,
    duration_s: float | None = None,
    cache: Cache | None = None,
) -> tuple[np.ndarray, int]:
    """Decode any ffmpeg-readable input to mono float32 at ``sr``.

    Cached as raw float32 under the media digest *and* the decode parameters, so changing
    the sample rate does not silently reuse the wrong array.
    """
    p = Path(path)
    name = None
    if cache is not None:
        name = f"{file_digest(p)}-{key_for('audio', sr, start_s, duration_s)}.f32"
        hit = cache.path("media", name)
        if hit.exists() and hit.stat().st_size > 0:
            return np.fromfile(hit, dtype=np.float32), sr

    cmd = [ffmpeg_path(), "-v", "error", "-nostdin"]
    if start_s:
        cmd += ["-ss", f"{start_s:.3f}"]
    cmd += ["-i", str(p)]
    if duration_s:
        cmd += ["-t", f"{duration_s:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    res = _run(cmd, timeout=3600.0)
    if res.returncode != 0 or not res.stdout:
        raise MediaError(
            f"could not decode audio from {p.name}: "
            f"{res.stderr.decode(errors='replace')[:400] or 'no audio stream?'}"
        )
    x = np.frombuffer(res.stdout, dtype=np.float32).copy()
    if cache is not None and name:
        with cache.writing("media", name) as tmp:
            x.tofile(tmp)
    return x, sr


def extract_frames(
    path: str | Path,
    out_dir: str | Path,
    every_s: float = 10.0,
    max_frames: int = 60,
    width: int | None = 1280,
) -> list[Path]:
    """Sample frames from a video as PNGs, evenly in time.

    PNG rather than JPEG: these frames feed shadow-angle measurement and ridge filters, and
    a second round of JPEG blocking on top of the source compression adds gradient artifacts
    exactly where those modules look.
    """
    p = Path(path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    existing = sorted(out.glob("frame_*.png"))
    if existing:
        return existing
    vf = [f"fps=1/{max(every_s, 0.001):g}"]
    if width:
        vf.append(f"scale={width}:-2:flags=lanczos")
    cmd = [
        ffmpeg_path(), "-v", "error", "-nostdin", "-i", str(p),
        "-vf", ",".join(vf), "-frames:v", str(max_frames),
        "-fps_mode", "vfr", str(out / "frame_%04d.png"),
    ]
    res = _run(cmd, timeout=1800.0)
    frames = sorted(out.glob("frame_*.png"))
    if not frames and res.returncode != 0:
        raise MediaError(f"frame extraction failed: {res.stderr.decode(errors='replace')[:400]}")
    return frames


def frame_time(index_1based: int, every_s: float) -> float:
    """Media-relative time of the n-th frame produced by :func:`extract_frames`."""
    return (index_1based - 1) * every_s


def row_luminance(
    path: str | Path,
    sr_rows: int | None = None,
    max_seconds: float | None = None,
    width: int = 64,
) -> tuple[np.ndarray, float]:
    """Per-row mean luminance of every frame, concatenated — the rolling-shutter ENF signal.

    Returns ``(series, effective_sample_rate)``. A 30 fps 1080-row sensor yields an effective
    rate near 32 kHz, which is what makes ENF recoverable from ordinary video at all
    (DESIGN.md §4.2). The frame is downscaled horizontally first: only the row *mean* is
    wanted, and averaging 64 columns instead of 1920 costs nothing in signal while cutting
    the decode an order of magnitude.

    Note the assumption: rows are assumed read out uniformly across the frame interval with
    no inter-frame blanking. Real sensors have blanking, which inserts a small periodic gap
    and spreads the ENF peak slightly. The ENF matcher tolerates that; it is why video ENF
    is less precise than audio ENF.
    """
    import cv2

    p = Path(path)
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise MediaError(f"OpenCV could not open {p.name}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if fps <= 0:
            raise MediaError("video reports no frame rate; cannot derive a row sample rate")
        rows_target = None
        series: list[np.ndarray] = []
        n_frames = 0
        limit = int(max_seconds * fps) if max_seconds else None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.ndim == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h = frame.shape[0]
            rows_target = rows_target or h
            if h != rows_target:
                break                                   # resolution change: stop, do not interpolate
            small = cv2.resize(frame, (width, h), interpolation=cv2.INTER_AREA)
            series.append(small.mean(axis=1).astype(np.float32))
            n_frames += 1
            if limit and n_frames >= limit:
                break
        if not series:
            raise MediaError("no frames decoded")
        out = np.concatenate(series)
        return out, float(fps * rows_target)
    finally:
        cap.release()


def frame_luminance(path: str | Path, max_seconds: float | None = None) -> tuple[np.ndarray, float]:
    """Mean luminance per frame — the light-flicker ENF signal. ``(series, fps)``."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise MediaError(f"OpenCV could not open {Path(path).name}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if fps <= 0:
            raise MediaError("video reports no frame rate")
        vals: list[float] = []
        limit = int(max_seconds * fps) if max_seconds else None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.ndim == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            vals.append(float(frame.mean()))
            if limit and len(vals) >= limit:
                break
        return np.asarray(vals, float), float(fps)
    finally:
        cap.release()


# ------------------------------------------------------------------------------ URL inputs


def is_url(s: str) -> bool:
    return str(s).lower().startswith(("http://", "https://"))


def fetch_url(url: str, ctx: RunContext, dest_dir: str | Path | None = None) -> Path:
    """Download media with ``yt-dlp`` into the cache.

    doppler-locate's hard-won lesson is applied: fetch the **whole** track with yt-dlp's
    chunked downloader and cut sections locally. ``--download-sections`` on a long archived
    livestream stalls (YouTube throttles the single long HTTP response) and, worse, puts
    timestamps on the section's clock rather than the video's, which silently corrupts every
    downstream time reference.
    """
    ctx.allow_network("yt-dlp", f"the URL you asked to download ({_host(url)})")
    out_dir = Path(dest_dir) if dest_dir else ctx.cache.dir("media") / "downloads"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmpl = str(out_dir / "%(id)s.%(ext)s")
    cmd = [
        "yt-dlp", "--no-playlist", "--no-progress", "--no-warnings",
        "-f", "bestaudio/best", "-o", tmpl, "--print", "after_move:filepath", url,
    ]
    res = _run(cmd, timeout=3600.0)
    if res.returncode != 0:
        raise MediaError(f"yt-dlp failed: {res.stderr.decode(errors='replace')[:500]}")
    lines = [ln.strip() for ln in res.stdout.decode(errors="replace").splitlines() if ln.strip()]
    if not lines:
        raise MediaError("yt-dlp reported no output file")
    return Path(lines[-1])


def url_metadata(url: str, ctx: RunContext) -> dict[str, Any]:
    """yt-dlp metadata without downloading.

    ``release_timestamp`` is the prize: for an archived livestream it is the UTC start of the
    stream, which converts media time to wall-clock time and unlocks every time-dependent
    module. It is an upstream-reported value and can be minutes off, so it is recorded as a
    hint with that caveat rather than trusted as a clock.
    """
    ctx.allow_network("yt-dlp", f"the URL you asked about ({_host(url)})")
    res = _run(["yt-dlp", "-J", "--no-playlist", "--no-warnings", url], timeout=300.0)
    if res.returncode != 0:
        raise MediaError(f"yt-dlp metadata failed: {res.stderr.decode(errors='replace')[:400]}")
    d = json.loads(res.stdout or b"{}")
    return {
        "id": d.get("id"),
        "title": d.get("title"),
        "release_timestamp": d.get("release_timestamp"),
        "timestamp": d.get("timestamp"),
        "upload_date": d.get("upload_date"),
        "duration": d.get("duration"),
        "was_live": d.get("was_live"),
        "audio_bitrates": sorted(
            {int(f["abr"] * 1000) for f in d.get("formats", []) if f.get("abr")}
        ),
    }


def _host(url: str) -> str:
    from urllib.parse import urlparse

    try:
        return urlparse(url).netloc or "an external host"
    except Exception:  # noqa: BLE001
        return "an external host"


# ------------------------------------------------------------------------------- the bundle


@dataclass
class MediaBundle:
    """Everything the analyzers need about one input, resolved once and shared."""

    info: MediaInfo
    ctx: RunContext
    source_url: str | None = None
    url_meta: dict[str, Any] = field(default_factory=dict)
    _frames: list[Path] | None = field(default=None, repr=False)
    frame_every_s: float = 10.0

    @classmethod
    def open(cls, source: str | Path, ctx: RunContext, frame_every_s: float = 10.0) -> MediaBundle:
        url = None
        meta: dict[str, Any] = {}
        src = str(source)
        if is_url(src):
            url = src
            try:
                meta = url_metadata(src, ctx)
                if meta.get("audio_bitrates") and max(meta["audio_bitrates"]) < 6000:
                    ctx.log(
                        "  warning: every audio format is under 6 kbit/s — this stream almost "
                        "certainly has a silent audio track, so acoustic modules will find nothing"
                    )
            except MediaError as exc:
                ctx.log(f"  note: {exc}")
            path = fetch_url(src, ctx)
        else:
            path = Path(src)
        return cls(probe(path, ctx), ctx, source_url=url, url_meta=meta, frame_every_s=frame_every_s)

    @property
    def has_audio(self) -> bool:
        return self.info.kind == "audio" or self.info.has_audio

    @property
    def has_frames(self) -> bool:
        return self.info.kind in ("video", "image")

    def audio(self, sr: int = DOPPLER_SR, start_s: float = 0.0, duration_s: float | None = None):
        return load_audio(self.info.path, sr, start_s, duration_s, cache=self.ctx.cache)

    def frames(self, max_frames: int = 60) -> list[Path]:
        if self.info.kind == "image":
            return [self.info.path]
        if self._frames is None:
            d = self.ctx.cache.dir("frames") / f"{self.info.digest}-{key_for(self.frame_every_s, max_frames)}"
            self._frames = extract_frames(
                self.info.path, d, every_s=self.frame_every_s, max_frames=max_frames
            )
        return self._frames

    def media_time_to_utc(self, t_media: float) -> float | None:
        """Convert media-relative seconds to POSIX UTC, if anything establishes a clock.

        Only ``release_timestamp`` from an archived livestream does so here; EXIF timestamps
        are handled by that analyzer, which knows about the offset tags. Returns ``None``
        when the clock is unknown, which every caller must handle — guessing a clock is how
        a whole analysis silently lands on the wrong day.
        """
        rel = self.url_meta.get("release_timestamp")
        if rel:
            return float(rel) + float(t_media)
        return None


def set_blas_threads(n: int = 1) -> None:
    """Pin BLAS to ``n`` threads before forking a process pool.

    Without this, every worker spawns a full thread pool of its own and an 8-way process
    pool on a 16-core machine becomes 128 threads fighting for cache. Must be called before
    numpy is first used in the workers, hence at pool setup.
    """
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, str(n))
