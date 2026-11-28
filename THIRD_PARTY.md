# Third-party code, data and attribution

AeroLocate stands on two independent open reimplementations of the propeller-Doppler method,
and on a handful of free public data sources. This file records exactly what is reused, what
is re-implemented, and under what licence.

---

## Code

### `dopplertrack` — a dependency, not a copy

- **Author:** MacCallister Higgins
- **Source:** <https://github.com/mjshiggins/dopplertrack> · PyPI `dopplertrack`
- **Licence:** MIT
- **How it is used:** declared as a runtime dependency (`dopplertrack>=0.3.0`). AeroLocate's
  Doppler module is an **adapter** over it; no code is copied.

Specifically, AeroLocate calls:

| Upstream | Used for |
|---|---|
| `dopplertrack.audio.compute_spectrogram`, `Spectrogram` | the whitened high-resolution low-band STFT |
| `dopplertrack.tracks.detect_events`, `fit_event`, `ridge`, `local_whiten` | flyover detection and the ideal-curve fit |
| `dopplertrack.doppler.*` | emission-time Doppler physics |
| `dopplertrack.geo.*` | WGS-84 / ECEF / ENU conversions, re-exported by `aerolocate.geo` |
| `dopplertrack.search.run_search`, `DayIndex`, `rescore_with_extra` | the pairs-first continental search |
| `dopplertrack.pipeline.fetch`, `best_per_pair` | the adsb.lol day index |
| `dopplertrack.terrain.Terrain` | AWS Terrain Tiles elevation |

**Two pieces exist on upstream `main` but not in the pinned 0.3.0 release**, so they are
implemented in AeroLocate instead (see DECISIONS.md D1):

- `verdict.py` — the null-distribution verdict. AeroLocate's `aerolocate/verdict.py` is an
  independent implementation of the same statistical argument, generalised from "flight pairs
  sharing a flight" to spatial exclusion plus cluster thinning, because multi-modal fusion
  produces dense hypothesis clusters that upstream's search does not.
- the broadband-burst flag — `aerolocate/analyzers/flyover.py:burst_mask` /
  `burst_fraction` follow upstream's method closely. MIT, attributed here.

### `doppler-locate` — re-implemented, portably

- **Author:** digitalis-p
- **Source:** <https://github.com/digitalis-p/doppler-locate>
- **Licence:** MIT
- **How it is used:** **not** a dependency. It is not published on PyPI and is oriented to
  Linux with GTK 4, CUDA, systemd and the GitHub CLI. Its distinctive contributions are
  re-implemented in portable numpy/scipy, with attribution:

| Contribution | Where it lives in AeroLocate |
|---|---|
| The log-frequency **matched-filter detector** — on a log axis a straight flyby is one fixed template per `(v, τ)`, so `f0` is only a vertical shift | `analyzers/flyover.py` (`build_templates`, `scan`, `peaks`) |
| The **confidence rule**: a flyby fit must follow the traced ridge to within 1 % of its frequency (real ≤ 0.5 %, junk ≥ 1.2 %) — the matched-filter score alone is a poor discriminator | `analyzers/flyover.py:confidence` |
| **Geometric source classification**: `d < 150 m` or `v < 30 m/s` ⇒ road vehicle, person or machinery, not an aircraft | `analyzers/flyover.py:classify` |
| **Harmonic-component merging** by small-integer frequency ratio within `max(25 s, τ/2)` | `analyzers/flyover.py:merge_components` |
| **Steady-tone suppression** by a running median per frequency row | `analyzers/flyover.py:suppress_steady` |
| **GFS winds and temperature aloft** in the forward model | **not implemented**; specified in DESIGN.md §4.1 and §1.2, behind the optional `grib` extra |
| The **ADS-B ground-truth check** (what flyovers a recording *should* contain at a known place and clock) | `analyzers/doppler.py:point_score`, reached via `--point`, serves the same purpose: it scores a suspected location instead of searching |
| **Synthetic recordings** rendered from real trajectories, for end-to-end validation | `synth/doppler_synth.py` (straight-line geometry rather than real tracks, so it needs no ADS-B download) |
| Operational lessons: Hermite interpolation of 20 s-thinned traces, an FL350 altitude cap, ±8 s / ±8 % fit tolerances, `spawn` not `fork` for pools, the silent-audio-track bitrate tell | recorded in DESIGN.md §1.3 and applied throughout |

### The original method

The technique was popularised by **colsto**, in the video
["I discovered a sound that leaks your exact location"](https://www.youtube.com/watch?v=UytYrhYLOKI).
No code was released with it. The physics and the search strategy are the video author's;
both open reimplementations credit them, and so does AeroLocate.

The challenge recording and the video itself belong to their author and are **not** included
in this repository.

### Python dependencies

| Package | Licence | Why |
|---|---|---|
| numpy, scipy | BSD-3 | numerics throughout |
| pandas | BSD-3 | required at the `dopplertrack` boundary |
| polars | MIT | AeroLocate's own tabular work |
| Pillow | MIT-CMU | images, EXIF, terrarium DEM tiles |
| opencv-python-headless | Apache-2.0 | frames, masks, ridges, connected components |
| soundfile | BSD-3 | audio I/O |
| imageio-ffmpeg | BSD-2 | bundles a static `ffmpeg`, so decoding works out of the box |
| yt-dlp | Unlicense | URL inputs |
| requests | Apache-2.0 | every data client |
| matplotlib | PSF-based | report figures |
| FastAPI, uvicorn, Jinja2 | MIT / BSD-3 | the web interface |
| Leaflet (CDN, browser only) | BSD-2 | the map in the report and the UI |

Optional extras: numba (BSD-2), skyfield (MIT), pytesseract (Apache-2.0), eccodes (Apache-2.0),
h5py (BSD-3).

---

## Data sources

All free and public, with **no key and no registration** except where noted. What each request
discloses is listed in DESIGN.md §7; `--offline` forbids all of them.

| Need | Source | Licence | Notes |
|---|---|---|---|
| Historical ADS-B | [adsb.lol `globe_history`](https://github.com/adsblol) daily readsb dumps | ODbL | ~4 GB per UTC day streamed; **starts in 2023** |
| Aircraft engine class | OpenSky / tar1090-db mirrors of ICAO Doc 8643 | open | incomplete; unknown types are kept, never dropped |
| Elevation | [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) (Terrarium PNG) | various, open | read with Pillow, so no GDAL |
| Historical weather | [Open-Meteo archive](https://open-meteo.com/en/docs/historical-weather-api) (ERA5) | free for non-commercial use | no key; many coordinates per request |
| Lightning | [GOES GLM L2](https://registry.opendata.aws/noaa-goes/) on AWS Open Data | US public domain | Americas only; needs `h5py` |
| Winds / temperature aloft | [NOAA GFS 0.25°](https://registry.opendata.aws/noaa-gfs-bdp-pds/) on AWS Open Data | US public domain | needs `eccodes` |
| Grid frequency (GB) | [NESO open data](https://www.neso.energy/data-portal) | open | 1 s resolution |
| Grid frequency (Nordic) | [Fingrid open data](https://data.fingrid.fi/) | CC-BY-4.0 | 3 min historical |
| Grid frequency (DK1) | [Energi Data Service](https://www.energidataservice.dk/) | open | 1 s resolution |
| Map tiles | OpenStreetMap | ODbL | browser only; `--no-map-tiles` disables |

**North America has no free continuous grid-frequency archive known to this project.**
FNET/GridEye (University of Tennessee) measures exactly this continent-wide, but access is
restricted. A 60 Hz recording therefore normally cannot be ENF-timestamped without a
user-supplied reference, and the module says so rather than producing a meaningless match.

---

## AeroLocate's own licence

MIT — see [LICENSE](LICENSE). Data fetched at run time keeps its own licence, as listed above.
