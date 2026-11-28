"""Historical grid-frequency archives, for ENF matching.

There is **no free worldwide continuous ENF archive**, and this module does not pretend
otherwise. What exists is a handful of transmission operators who publish their own measured
system frequency openly, at a resolution fine enough to be an ENF reference:

| Grid | Operator | Resolution | Access |
|---|---|---|---|
| Great Britain | NESO (ex National Grid ESO) | 1 s | open data portal, no key |
| Nordic (FI/SE/NO/DK-E) | Fingrid | 3 min (historical), 0.1 s (recent) | open API, no key |
| Denmark West / DK1 | Energi Data Service | 1 s | open API, no key |

North America has no comparable free continuous source known to this project. FNET/GridEye
(University of Tennessee) measures exactly this, continent-wide, but access is restricted.
That gap is why :mod:`aerolocate.analyzers.enf` has a third mode that returns only a regional
prior, and says so, instead of quietly producing a meaningless match.

Adding a grid is one :class:`Grid` entry plus a parser. The interface is deliberately narrow:
given a UTC range, return ``(unix_times, frequencies_hz)``.

Resolution is the binding constraint on accuracy. A 3-minute series cannot timestamp a
recording to better than a few minutes however good the correlation is, so each grid declares
its resolution and the ENF analyzer reports the achievable precision rather than implying the
correlation peak's sub-sample position is meaningful.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import requests

from ..cache import key_for
from ..context import RunContext


@dataclass
class Grid:
    name: str
    label: str
    nominal_hz: float
    resolution_s: float
    #: Countries whose grid this series represents, for reporting.
    countries: tuple[str, ...]
    fetch: Callable[[float, float, RunContext], tuple[np.ndarray, np.ndarray] | None] = field(repr=False, default=None)  # type: ignore[assignment]
    notes: str = ""


def _iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _day(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d")


def _get(url: str, ctx: RunContext, params: dict | None = None) -> requests.Response:
    r = requests.get(url, params=params, timeout=ctx.timeout_s,
                     headers={"User-Agent": "aerolocate/0.1 (+https://github.com/)"})
    r.raise_for_status()
    return r


# ------------------------------------------------------------------------- Great Britain

_NESO_SQL = (
    "https://api.neso.energy/api/3/action/datastore_search_sql"
)
_NESO_RESOURCE_HINT = (
    "The NESO open data portal publishes 1-second system frequency as monthly CSV resources "
    "under the 'historic-frequency-data' dataset."
)


def _fetch_neso(t0: float, t1: float, ctx: RunContext):
    """GB system frequency at 1 s from the NESO open data portal.

    The portal exposes monthly CSV resources rather than a time-range endpoint, so this walks
    the dataset's resource list, picks the months the request touches and downloads those.
    """
    ctx.allow_network(
        "NESO open data (GB grid frequency)",
        f"the UTC date range {_day(t0)}..{_day(t1)} — no media, no coordinates",
    )
    key = f"neso-{key_for(_day(t0), _day(t1))}.csv"
    cached = ctx.cache.path("enf", key)
    if cached.exists():
        return _parse_csv_series(cached.read_text(encoding="utf-8", errors="replace"))

    meta = _get(
        "https://api.neso.energy/api/3/action/package_show",
        ctx, params={"id": "system-frequency-data"},
    ).json()
    resources = (meta.get("result") or {}).get("resources") or []
    want_months = {
        dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m")
        for t in (t0, t1, (t0 + t1) / 2)
    }
    chosen = [
        r for r in resources
        if str(r.get("format", "")).lower() == "csv"
        and any(m in str(r.get("name", "")) + str(r.get("url", "")) for m in want_months)
    ]
    if not chosen:
        raise RuntimeError(
            f"no NESO CSV resource covers {sorted(want_months)}. {_NESO_RESOURCE_HINT}"
        )
    texts = []
    for r in chosen[:2]:
        texts.append(_get(r["url"], ctx).text)
    blob = "\n".join(texts)
    with ctx.cache.writing("enf", key) as tmp:
        tmp.write_text(blob, encoding="utf-8")
    return _parse_csv_series(blob, t0, t1)


# --------------------------------------------------------------------------------- Nordic


def _fetch_fingrid(t0: float, t1: float, ctx: RunContext):
    """Nordic system frequency from Fingrid's open data.

    Dataset 177 is the 3-minute historical frequency series, which is open and needs no key.
    The 0.1 s series (dataset 191) is only retained for recent weeks and is rate-limited, so
    it is tried first and the 3-minute series is the fallback.
    """
    ctx.allow_network(
        "Fingrid open data (Nordic grid frequency)",
        f"the UTC date range {_day(t0)}..{_day(t1)} — no media, no coordinates",
    )
    key = f"fingrid-{key_for(_iso(t0), _iso(t1))}.json"
    hit = ctx.cache.get_json("enf", key)
    if hit:
        return np.asarray(hit["t"], float), np.asarray(hit["f"], float)

    last_err: Exception | None = None
    for ds in (191, 177):
        try:
            r = _get(
                f"https://data.fingrid.fi/api/datasets/{ds}/data",
                ctx,
                params={
                    "startTime": _iso(t0), "endTime": _iso(t1),
                    "format": "json", "pageSize": 20000,
                },
            )
            rows = r.json()
            if isinstance(rows, dict):
                rows = rows.get("data") or rows.get("events") or []
            ts, fs = [], []
            for row in rows:
                stamp = row.get("startTime") or row.get("start_time") or row.get("time")
                val = row.get("value")
                if stamp is None or val is None:
                    continue
                ts.append(dt.datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp())
                fs.append(float(val))
            if len(ts) > 30:
                ctx.cache.put_json("enf", key, {"t": ts, "f": fs, "dataset": ds})
                order = np.argsort(ts)
                return np.asarray(ts, float)[order], np.asarray(fs, float)[order]
        except Exception as exc:                                   # noqa: BLE001
            last_err = exc
    if last_err:
        raise last_err
    return None


# -------------------------------------------------------------------------------- Denmark


def _fetch_energidataservice(t0: float, t1: float, ctx: RunContext):
    """DK1 (western Denmark) 1 s frequency from Energi Data Service."""
    ctx.allow_network(
        "Energi Data Service (DK1 grid frequency)",
        f"the UTC date range {_day(t0)}..{_day(t1)} — no media, no coordinates",
    )
    key = f"eds-{key_for(_iso(t0), _iso(t1))}.json"
    hit = ctx.cache.get_json("enf", key)
    if hit:
        return np.asarray(hit["t"], float), np.asarray(hit["f"], float)
    r = _get(
        "https://api.energidataservice.dk/dataset/FrequencyDk1",
        ctx,
        params={
            "start": _iso(t0)[:19], "end": _iso(t1)[:19],
            "limit": 100000, "sort": "Minutes1UTC asc",
        },
    )
    payload = r.json()
    rows = payload.get("records") or payload.get("result", {}).get("records") or []
    ts, fs = [], []
    for row in rows:
        stamp = row.get("Minutes1UTC") or row.get("TimeUTC") or row.get("Time")
        val = row.get("Frequency") or row.get("FrequencyHz")
        if stamp is None or val is None:
            continue
        ts.append(dt.datetime.fromisoformat(str(stamp).replace("Z", "+00:00") + ("+00:00" if "T" in str(stamp) and "+" not in str(stamp) and "Z" not in str(stamp) else "")).timestamp())
        fs.append(float(val))
    if len(ts) < 30:
        return None
    ctx.cache.put_json("enf", key, {"t": ts, "f": fs})
    order = np.argsort(ts)
    return np.asarray(ts, float)[order], np.asarray(fs, float)[order]


# -------------------------------------------------------------------------------- parsing


def _parse_csv_series(text: str, t0: float | None = None, t1: float | None = None):
    """Parse a ``timestamp,frequency`` CSV with an unknown header and column order."""
    reader = csv.reader(io.StringIO(text))
    ts: list[float] = []
    fs: list[float] = []
    ti = fi = None
    for row in reader:
        if not row or len(row) < 2:
            continue
        if ti is None:
            low = [c.strip().lower() for c in row]
            for i, c in enumerate(low):
                if any(k in c for k in ("time", "date", "dtm")):
                    ti = i
                if "freq" in c:
                    fi = i
            if ti is not None and fi is not None:
                continue
            ti, fi = 0, 1                                  # headerless
        try:
            stamp = str(row[ti]).strip().replace("Z", "+00:00")
            d = dt.datetime.fromisoformat(stamp)
            if d.tzinfo is None:
                d = d.replace(tzinfo=dt.timezone.utc)
            val = float(row[fi])
        except (ValueError, IndexError, TypeError):
            continue
        if not (40.0 < val < 70.0):
            continue
        u = d.timestamp()
        if t0 is not None and not (t0 - 3600 <= u <= (t1 or t0) + 3600):
            continue
        ts.append(u)
        fs.append(val)
    if len(ts) < 30:
        return None
    order = np.argsort(ts)
    return np.asarray(ts, float)[order], np.asarray(fs, float)[order]


# --------------------------------------------------------------------------------- registry

GRIDS: tuple[Grid, ...] = (
    Grid("neso", "Great Britain (NESO)", 50.0, 1.0, ("GB",), _fetch_neso,
         "1 s resolution; monthly CSV resources on the NESO open data portal"),
    Grid("fingrid", "Nordic (Fingrid)", 50.0, 180.0, ("FI", "SE", "NO", "DK"), _fetch_fingrid,
         "3 min historical; the 0.1 s series is retained only for recent weeks"),
    Grid("energidataservice", "Denmark DK1 (Energi Data Service)", 50.0, 1.0, ("DK",),
         _fetch_energidataservice, "1 s resolution"),
)


def grids_for_nominal(nominal_hz: float, tol: float = 2.0) -> list[Grid]:
    """Grids whose nominal frequency matches a measurement, finest resolution first."""
    hits = [g for g in GRIDS if abs(g.nominal_hz - nominal_hz) <= tol]
    return sorted(hits, key=lambda g: g.resolution_s)


def fetch(grid: Grid, t0: float, t1: float, ctx: RunContext):
    """``(times, freqs)`` for a grid over a UTC range, or ``None`` if unavailable."""
    if grid.fetch is None:
        return None
    return grid.fetch(t0, t1, ctx)


def describe() -> list[dict]:
    """For ``aerolocate doctor``: what references exist and at what resolution."""
    return [
        {
            "name": g.name,
            "label": g.label,
            "nominal_hz": g.nominal_hz,
            "resolution_s": g.resolution_s,
            "countries": list(g.countries),
            "notes": g.notes,
        }
        for g in GRIDS
    ]


NO_FREE_SOURCE_NOTE = (
    "No free continuous grid-frequency archive is known to this project for North America, "
    "so a 60 Hz recording normally cannot be timestamped without a user-supplied reference. "
    "FNET/GridEye measures exactly this continent-wide, but access is restricted."
)


def __getattr__(name: str):      # pragma: no cover - module-level convenience
    if name == "json":
        return json
    raise AttributeError(name)
