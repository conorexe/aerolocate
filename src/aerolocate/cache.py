"""One content-addressed on-disk cache for every expensive thing AeroLocate fetches.

Namespaces (see DESIGN.md §3.4): ``media``, ``adsb``, ``dem``, ``gfs``, ``glm``, ``enf``,
``weather``, ``frames``.

Two properties matter and are easy to get wrong:

* **Write-then-rename.** A multi-GB ADS-B index or a DEM tile is read concurrently by
  worker processes. Writing in place lets a worker read a half-written file and fail in a
  way that looks like corrupt upstream data. Every write here goes to a PID-suffixed
  temporary beside the target and is then atomically renamed (the pattern is lifted from
  ``dopplertrack.terrain``, which already does this correctly).
* **Keys that include the parameters.** A spectrogram cached under the media hash alone is
  wrong the moment someone changes the STFT length. Keys hash the input *and* the
  parameters that produced the artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

NAMESPACES = ("media", "frames", "adsb", "dem", "gfs", "glm", "enf", "weather", "misc")

_READ_CHUNK = 1 << 20


def file_digest(path: str | Path, length: int = 16) -> str:
    """SHA-256 of a file's bytes, truncated. Streamed, so a 4 GB video is fine."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_READ_CHUNK):
            h.update(chunk)
    return h.hexdigest()[:length]


def key_for(*parts: Any, length: int = 16) -> str:
    """A stable digest of any JSON-representable parameters.

    ``sort_keys`` matters: a dict's iteration order must not change the key, or the cache
    silently misses every other run.
    """
    blob = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:length]


class Cache:
    """A directory per namespace under one root."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or os.environ.get("AEROLOCATE_CACHE") or Path.home() / ".cache" / "aerolocate")

    def dir(self, namespace: str) -> Path:
        if namespace not in NAMESPACES:
            raise ValueError(f"unknown cache namespace {namespace!r}; use one of {NAMESPACES}")
        d = self.root / namespace
        d.mkdir(parents=True, exist_ok=True)
        return d

    def path(self, namespace: str, name: str) -> Path:
        return self.dir(namespace) / name

    def has(self, namespace: str, name: str) -> bool:
        p = self.path(namespace, name)
        return p.exists() and p.stat().st_size > 0

    @contextmanager
    def writing(self, namespace: str, name: str) -> Iterator[Path]:
        """Yield a temporary path; rename it over the target on a clean exit.

        A failed or interrupted write leaves no file at the target, so ``has()`` stays
        truthful and the next run refetches instead of reading a stub.
        """
        final = self.path(namespace, name)
        final.parent.mkdir(parents=True, exist_ok=True)
        # The marker goes *before* the suffix, not after. `np.savez` silently appends ".npz"
        # to any path that does not already end in it, so a temporary named "x.npz.123.part"
        # is written to "x.npz.123.part.npz" and the rename then fails on a missing file.
        tmp = final.with_name(f"{final.stem}.{os.getpid()}.part{final.suffix}")
        try:
            yield tmp
            if not tmp.exists():
                raise RuntimeError(f"nothing was written to {tmp}")
            os.replace(tmp, final)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    # ------------------------------------------------------------------ JSON helpers

    def get_json(self, namespace: str, name: str) -> Any | None:
        p = self.path(namespace, name)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            p.unlink(missing_ok=True)   # a corrupt cache entry must not be sticky
            return None

    def put_json(self, namespace: str, name: str, obj: Any) -> Path:
        with self.writing(namespace, name) as tmp:
            tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
        return self.path(namespace, name)

    # ------------------------------------------------------------------ maintenance

    def usage(self) -> dict[str, tuple[int, int]]:
        """``{namespace: (file_count, bytes)}`` for ``aerolocate cache --info``."""
        out: dict[str, tuple[int, int]] = {}
        for ns in NAMESPACES:
            d = self.root / ns
            if not d.exists():
                out[ns] = (0, 0)
                continue
            n = total = 0
            for f in d.rglob("*"):
                if f.is_file():
                    n += 1
                    total += f.stat().st_size
            out[ns] = (n, total)
        return out

    def clear(self, namespace: str | None = None) -> int:
        """Delete one namespace or the whole cache. Returns bytes freed."""
        targets = [self.root / namespace] if namespace else [self.root / n for n in NAMESPACES]
        freed = 0
        for d in targets:
            if not d.exists():
                continue
            for f in d.rglob("*"):
                if f.is_file():
                    freed += f.stat().st_size
            shutil.rmtree(d, ignore_errors=True)
        return freed


def human_bytes(n: int) -> str:
    x = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if x < 1024 or unit == "TB":
            return f"{x:.0f} {unit}" if unit == "B" else f"{x:.1f} {unit}"
        x /= 1024
    return f"{x:.1f} TB"
