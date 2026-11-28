# AeroLocate — Design

Multi-modal geolocation and chronolocation of photos, video and audio from physical
signals in the media itself.

Status of this document: written 2026-11-28, before implementation, from a close reading
of the two reference Doppler implementations (commit `2d899bb` of `mjshiggins/dopplertrack`,
commit `ed84e0f` of `digitalis-p/doppler-locate`). It records what is reused, what is new,
and every engineering decision with its reason. `DECISIONS.md` carries the running log of
decisions made during implementation.

> **Responsible use.** This tool exists because ambient physical signals — aircraft tones
> below the threshold of hearing, mains hum, shadow angles, thunder — leak where and when a
> recording was made. Use it on your own media, on consenting subjects, on public
> verification challenges, or in authorised journalism, forensics and research. Do not use it
> to locate people who have not chosen to share where they are. Every run prints this notice.

---

## 1. What the references established

Both reference repositories independently reimplement the propeller-Doppler + ADS-B method
from colsto's video, and both reached the same answer on the same challenge recording. Their
agreement is the strongest evidence available that the method is sound, and the places where
they *differ* are where the engineering risk lives.

### 1.1 The shared physics (treat as settled; do not re-derive)

Both repos agree on all of the following, and AeroLocate adopts them unchanged:

- **Emission-time (retarded) kinematics.** The pitch heard at receive time `t` was set by
  the radial velocity at emission time `tau`, where `t = tau + R(tau)/c`. Using the radial
  velocity at receive time gives a curve of the *wrong shape*, not merely a delayed one.
  `doppler-locate/physics.py` even keeps `linear_flyby_naive` around to demonstrate this.
- **`f = f0 · c / (c + v_r)`**, `v_r` positive when receding.
- **Delayed CPA time** `t_cpa_delayed = tau_cpa + d_cpa/c` is the observable; the emission-time
  CPA is not.
- **Slant distance, not ground distance**, with observer elevation from a DEM.
- **Whitening before anything else.** Subtract a per-frequency-bin running median so that
  mains hum and stationary machinery flatten out and only *changing* tones survive. Both
  repos found that intermittent steady tones otherwise attract wrong candidates
  (doppler-locate names 107, 160 and 241 Hz in the challenge recording specifically).
- **The silence filter**: a candidate observer must not have heard another propeller flight
  pass closer, in between the two events. Both implement it; it is the single most effective
  geometric discriminator after the two-event join.
- **Locked two-event scoring**: one audio-clock shift shared by both events, with `f0`
  swept per event. doppler-locate's notes are emphatic that a far, flat event cannot anchor
  the clock by itself.
- **Exclude known jets, keep unknown types.** Jet noise is broadband, high-pitched and
  absorbed over kilometres. The ICAO type tables are incomplete (doppler-locate names PA28
  as missing), so an unknown type must not be dropped.

### 1.2 Where they differ, and which side AeroLocate takes

| Question | dopplertrack | doppler-locate | AeroLocate |
|---|---|---|---|
| Candidate generation | Join **flight pairs** on geometry first (KD-tree over 10 s buckets), then lay ground points only in the "lens" where both could be heard | Lay a **200 m grid** over the whole search area, compute every flight's CPA to every cell | **Pairs-first** (dopplertrack). It stays cheap under the wide tolerances an *automatic* fit needs; a grid needs tight hand-fitted ranges or it explodes. doppler-locate itself reports 34 GB peak RAM and a 26 GB cap script. |
| Atmosphere | Still air, `c` from a single temperature | **GFS winds + temperature aloft**, path-mean sound speed | **Specified but not implemented** (see §4.1). doppler-locate's measurement is compelling — the event-1 residual at the truth drops 0.55 Hz → 0.21 Hz, and a wind fitted from the audio alone (14.4 m/s from 316°) independently agrees with GFS (15.1 m/s from 322°) — but it needs GRIB2 decoding through `eccodes`, which is a system-library dependency, and whether it changes the *ranking* at continental scale is unmeasured. AeroLocate runs in still air today and says so. |
| Detector | Grid search + Nelder–Mead of an ideal curve in sliding windows | **Matched filter**: on a log-frequency axis a straight flyby is one fixed template per `(v, τ=d/v)`, so `f0` is only a vertical shift; 108 templates cross-correlated by FFT | **Both, as cross-checks.** They fail differently, which is exactly what an automatic tool wants. The matched filter is much faster over long recordings; the Nelder–Mead refit is what produces usable event parameters. |
| Confidence of a detection | Score = brightness under the curve | **Fit residual relative to frequency** (real ≤ 0.5 %, junk ≥ 1.2 %, cut at 1 %) | **Residual-relative-to-frequency.** doppler-locate measured that matched-filter score alone is a poor discriminator (39 "medium+" hits, only 4 matching ADS-B) and that the residual separates them. Adopted verbatim, with its calibration caveat recorded. |
| Verdict | **Null distribution of the thousands of wrong pairs the same search scored**, exponential tail, `p = exp(-gap/m)` | Score margin, judged by eye | **Null distribution (dopplertrack), generalised to all modalities.** This is dopplertrack's most valuable single contribution and the thing that makes the output honest: every search returns a winner, including a search over a box that cannot contain the answer. A margin is not a confidence. |
| Non-aircraft sources | Broadband-burst flag on events | **Classify by fitted geometry**: `d < 150 m` or `v < 30 m/s` ⇒ road vehicle / person / machinery, not aircraft | Adopt doppler-locate's rule *and* dopplertrack's burst flag. A truck passing a microphone makes a textbook Doppler curve. |
| Compute | numpy + process pool | numba + optional CUDA | **numpy + process pool, numba optional.** CUDA kernels are a maintenance liability for a cross-platform tool, and dopplertrack reaches the same ranking on 16 CPU threads in 18 min. |

### 1.3 Hard-won operational facts from the references

These cost the reference authors real time and are reproduced here so AeroLocate does not
rediscover them:

- adsb.lol thins straight-and-level traces to ~20 s sampling → **Hermite interpolation using
  the reported velocity**, not linear interpolation of position.
- An **altitude cap of 15,000 ft silently dropped the event-1 aircraft** (a PC-12 at
  17,250 ft). Cap at FL350 or not at all.
- Straight-line fits are **biased** when the aircraft descends or slows: CPA time by several
  seconds (`≈ w·d/v²`), `f0` by up to ~6 % (doppler-locate's event 2 fits 134.4 Hz where the
  true geometry needs ~126 Hz). Hence **±8 s offset and ±8 % f0 tolerances** — wide
  tolerances are a physical requirement, not sloppiness.
- One aircraft shows **several tonal components** (a PC-12 shows a 113 Hz blade pass and a
  141 Hz 5:4 shaft harmonic) whose independent fits disagree by ~20 s in CPA time. Merge
  detections by small-integer frequency ratio within `max(25 s, τ/2)`.
- Use **`spawn`, not `fork`**, for process pools once FFT or numba threads have run.
- **adsb.lol history starts in 2023.** Anything earlier cannot be Doppler-located from free
  data at all. (This killed doppler-locate's attempt at the 2017 HWNDU streams.)
- Single-event mode could not be reproduced from free data: the faint curve's aircraft is
  simply **not in adsb.lol** (it was in the video author's paid Flightradar24 data, which has
  more receivers and MLAT). Free-data coverage of low, slow aircraft is the binding
  constraint, not the algorithm.
- Many webcam archives carry a **silent audio track** — an Opus bitrate near 3.6 kbit/s gives
  it away before downloading.

### 1.4 Reuse decision

`dopplertrack` **0.3.0 is published on PyPI under MIT** with the exact pipeline that ranked
the Oyster Bay truth 1st at 32 m over a continental search. AeroLocate therefore **depends on
it as a library** rather than reimplementing it. This is the single highest-leverage decision
in the project: the Doppler module becomes a thin adapter over proven, released, tested code,
and upstream fixes arrive for free.

`doppler-locate` is MIT but **not** on PyPI, is Linux-oriented (GTK 4, CUDA, systemd, `gh`
CLI), and its heavy modules assume numba + CUDA. Its distinctive pieces are therefore
**re-implemented in AeroLocate, portably and with attribution**: the GFS atmosphere, the
log-frequency matched-filter detector, the geometric source classifier, the residual-based
confidence rule, the ADS-B ground-truth checker, and the synthetic-recording generator.

Both licences and attributions are reproduced in `THIRD_PARTY.md`.

---

## 2. The problem AeroLocate actually solves

The references answer one question: *given audio containing propeller flyovers and a day of
ADS-B, where was the microphone?* They require the user to already know the UTC day.

AeroLocate answers a harder, more realistic question: *given a photo, a video or an audio
file and nothing else, where and when was it made?*

That changes the architecture in three ways:

1. **Time is an unknown, not an input.** ENF, celestial and shadow analysis produce *time*
   evidence. Doppler *consumes* time (you must know which day to fetch). So the pipeline is
   not a flat bag of analyzers — it has a dependency order, and time evidence must flow into
   the modules that need it.
2. **Different modalities produce different *kinds* of evidence.** A point with an
   uncertainty (EXIF GPS), a ranked candidate list (Doppler), a continuous constraint surface
   (shadow), a time window (ENF), a categorical region prior (OCR script → country set).
   These need a common currency before they can be combined.
3. **"Insufficient evidence" is the most common correct answer** and must be a first-class
   output, not a failure.

---

## 3. Architecture

```
                         ┌──────────────────────────────────────┐
  photo / video /        │  media.py — probe, decode, frames,   │
  audio / URL  ─────────►│  audio extraction, hashing, cache    │
                         └───────────────┬──────────────────────┘
                                         │  MediaBundle
                     ┌───────────────────┼────────────────────┐
                     ▼                   ▼                    ▼
            ┌────────────────┐  ┌─────────────────┐  ┌────────────────┐
  PASS 1    │ exif           │  │ enf             │  │ visual_cues    │
  "cheap,   │ (GPS? time?)   │  │ (time window,   │  │ (OCR → country │
   no net"  │                │  │  grid identity) │  │  prior, biome) │
            └───────┬────────┘  └────────┬────────┘  └───────┬────────┘
                    └──────────── TimePrior / RegionPrior ───┘
                                         │
                     ┌───────────────────┼────────────────────┐
                     ▼                   ▼                    ▼
            ┌────────────────┐  ┌─────────────────┐  ┌────────────────┐
  PASS 2    │ shadow/solar   │  │ celestial       │  │ thunder        │
  "needs    │ (lat×time      │  │ (moon alt/az    │  │ (GOES GLM      │
   time or  │  surface)      │  │  → point+time)  │  │  strike match) │
   region"  └───────┬────────┘  └────────┬────────┘  └───────┬────────┘
                    │                    │                   │
                    ▼                    ▼                   ▼
            ┌────────────────┐  ┌─────────────────┐  ┌────────────────┐
  PASS 3    │ doppler        │  │ aircraft_visual │  │ weather        │
  "needs    │ (dopplertrack: │  │ (contrail/plane │  │ (Open-Meteo    │
   a day"   │  ranked points)│  │  → ADS-B match) │  │  consistency)  │
            └───────┬────────┘  └────────┬────────┘  └───────┬────────┘
                    └────────────────────┬────────────────────┘
                                         ▼
                         ┌──────────────────────────────────────┐
                         │  fusion.py                           │
                         │  propose → evaluate → sum → rank     │
                         │  verdict.py → located / ambiguous /  │
                         │               insufficient           │
                         └───────────────┬──────────────────────┘
                                         ▼
                          evidence.json · report.html · map · CLI table
```

### 3.1 The evidence contract

Every analyzer returns a list of `Evidence` objects. One dataclass, JSON-serialisable, is
the entire interface between modules — so a new modality is one file plus a registry entry.

```python
@dataclass
class Evidence:
    analyzer: str                 # "doppler", "enf", "shadow", ...
    kind: EvidenceKind            # POINT | REGION | SURFACE | TIME | CATEGORICAL | DEVICE
    summary: str                  # one human-readable line
    confidence: float             # 0..1, the analyzer's own self-assessment
    weight: float                 # fusion reliability multiplier (config, not learned)
    detail: dict                  # analyzer-specific, always JSON-safe
    artifacts: list[Path]         # spectrograms, annotated frames, plots

    # --- the two methods fusion actually calls ---
    def propose(self) -> list[Proposal]:        # (lat, lon, t, logw) seeds; may be empty
    def log_likelihood(self, lat, lon, t) -> np.ndarray   # vectorised; 0.0 = no opinion
```

The split between `propose` and `log_likelihood` is the crux of the design:

- **Generative** analyzers (Doppler, EXIF, thunder, celestial) know *where to look*. They
  emit proposals.
- **Discriminative** analyzers (shadow, ENF, weather, visual cues) can only *score* a
  hypothesis someone else suggested. They implement `log_likelihood` and return `[]` from
  `propose`.
- Several do both (Doppler proposes its ranked points *and* can score an arbitrary point —
  `dopplertrack search --point LAT LON` is exactly that, and it is the cheapest check on a
  recording whose answer is already suspected).

A module with **no opinion** about a hypothesis returns `0.0`, not a small negative number.
This matters: it keeps fusion from quietly punishing candidates merely for being outside a
module's competence (e.g. a European candidate scored by a GOES-GLM thunder module that only
sees the Americas).

### 3.2 Fusion

```
1. Collect proposals from every generative analyzer.
2. Seed the hypothesis set: proposals ∪ (local jitter around each, for basin-of-attraction)
   ∪ (a global coarse grid, only if proposals are few).
3. For each hypothesis (lat, lon, t), sum every analyzer's log_likelihood × weight.
4. Rank. Refine the top-K locally (gradient-free, on the summed objective).
5. Verdict from the null distribution (§3.3).
6. Report the fused 95 % credible region's area, and the same area for each single module,
   so "did fusion actually help?" is answered with a number, not a claim.
```

Where **no** analyzer proposes — a photo with no EXIF, no aircraft, no stars, only a shadow
and a language cue — fusion falls back to the global grid and reports a **region**, honestly
labelled as such, never a spurious point. This is the expected outcome for most inputs.

Time is handled as a third hypothesis axis, seeded from ENF/EXIF/celestial windows and
discretised at a resolution each module declares it needs (ENF: seconds; shadow: minutes;
Doppler: the UTC day).

### 3.3 Verdict — generalising dopplertrack's null distribution

dopplertrack's insight, adopted as AeroLocate's global confidence model:

> At most one scored hypothesis is right; the rest are wrong *by construction* and were
> scored against the same media. They are therefore the null distribution for this input —
> what a wrong answer looks like *here*. Fit an exponential to the upper tail of the wrong
> hypotheses, and `p = exp(-gap / m)` is the chance a wrong winner would lead the next
> wrong hypothesis by the observed gap.

Generalisation needed for multi-modal fusion: "wrong by construction" must be defined
spatially rather than by shared flight. A hypothesis enters the null only if it is **farther
than `exclusion_km` from the winner** (default 5 km) — otherwise it is the same answer with
jitter and carries the winner's signal. This is the direct analogue of dopplertrack excluding
pairs that share a flight with the winner.

Thresholds inherited from dopplertrack, with its own calibration warning attached:
`located` at `p < 0.1`, `ambiguous` at `p < 0.5`, else `no match`. dopplertrack measured that
2 of 20 searches with no right answer among the candidates were still called "located", so
**`p < 0.1` is a weak claim and the tool says so in words on every run.**

### 3.4 Caching

One content-addressed cache, `~/.cache/aerolocate` (override `AEROLOCATE_CACHE`):

| Namespace | Contents | Size | Keyed on |
|---|---|---|---|
| `media/` | decoded audio, spectrograms, extracted frames | ~100 MB/hour of audio | SHA-256 of input + params |
| `adsb/` | one day index per UTC day (via dopplertrack `fetch`) | ~200 MB/day indexed, 4 GB streamed | date + bbox |
| `dem/` | AWS Terrain Tiles (terrarium PNG) | ~1 KB/tile | z/x/y |
| `gfs/` | GFS 0.25° analysis cycles, cropped | ~30 MB/cycle | cycle datetime |
| `glm/` | GOES GLM flash files | ~10 MB/hour | satellite + hour |
| `enf/` | grid frequency reference series | ~1 MB/day/grid | grid + date range |
| `weather/` | Open-Meteo responses | KB | lat/lon/date |

Everything is write-then-rename so concurrent worker processes never read a partial file
(lifted from dopplertrack's `terrain.py`, which already does this correctly).

**No user media ever leaves the machine.** Network calls carry a date, a bounding box or a
coordinate — never media, never a hash of media. §7 states the exact leakage surface, because
a bounding box *is* information about the search area.

---

## 4. Modules

### 4.1 Doppler + ADS-B (Tier 1, core) — `analyzers/doppler.py`

A thin adapter over `dopplertrack`, plus the three doppler-locate improvements.

| Stage | Implementation |
|---|---|
| Spectrogram | `dopplertrack.audio.compute_spectrogram` — 8192-pt STFT at 4 kHz, 40–450 Hz, per-bin running-median whitening |
| Detect | `dopplertrack.tracks.detect_events` **and** AeroLocate's port of doppler-locate's log-frequency matched filter; union, deduplicated by small-integer harmonic ratio |
| Classify | doppler-locate's rule: `d ≥ 150 m and v ≥ 30 m/s` ⇒ aircraft; else a close ground source |
| Confidence | doppler-locate's residual rule: `rms_residual / f_main ≤ 0.6 %` ⇒ high, `≤ 1.0 %` ⇒ medium, else low |
| Day selection | From EXIF, or from the ENF time window, or user-supplied. **If no time evidence exists, the Doppler module declines to run and says why** — a continental search costs a 4 GB download per candidate day, so guessing days is not acceptable behaviour. |
| Fetch | `dopplertrack.fetch` → adsb.lol `globe_history` day index, cached |
| Search | `dopplertrack.search.run_search` (pairs-first join → lens → gates → silence filter → locked scoring) |
| Atmosphere | **Not implemented.** The search runs in still air with `c` from a single temperature, as `dopplertrack` does. The GFS model is specified in §1.2 and reserved behind the optional `grib` extra; `eccodes` is a system-library dependency and the gain in *ranking* (as opposed to residual) is unmeasured. |
| Output | `POINT` proposals (ranked lat/lon with scores) + a `log_likelihood` that scores an arbitrary point, + `dopplertrack.verdict` as the module-local verdict |

**Accuracy target.** Reproduce dopplertrack's published Oyster Bay result: truth ranked 1st
of ~9,669 flight pairs, best point 32 m from truth, `p = 0.001`. Since AeroLocate *is*
dopplertrack for this stage, the target is reproduction, and the honest claim is "unchanged
from upstream" unless the GFS correction measurably improves it. **This has not yet been
re-measured in AeroLocate** (it needs the 60-minute recording plus a 4 GB ADS-B day);
`cases/oyster_bay.toml` ships ready to run it, and §6 says exactly what is and is not
validated.

### 4.2 ENF — Electrical Network Frequency (Tier 1) — `analyzers/enf.py`

**What ENF genuinely delivers, and what it does not.** This module's design is deliberately
conservative, because ENF is the easiest technique in this project to oversell.

ENF gives **time**, not location — except coarsely, through grid identity. The nominal
frequency (50 vs 60 Hz) splits the world into two large sets of countries. Matching the
*fluctuation pattern* against a specific grid's reference series then (a) timestamps the
recording, often to the second, and (b) identifies *which grid* it was on, if references for
several grids are available. Both are valuable, neither is a position fix.

**Extraction**

- *Audio*: bandpass around each harmonic of the nominal (50/100/150 Hz or 60/120/180 Hz),
  then instantaneous frequency per ~1 s frame. Two estimators, cross-checked: a
  high-resolution weighted-quadratic-interpolated STFT peak, and a Hilbert-transform phase
  derivative. Combine harmonics by SNR-weighted average after dividing out the harmonic
  number — the 3rd harmonic of mains hum is usually cleaner than the fundamental.
- *Video — light flicker*: mean luminance per frame. Usable when the frame rate and the
  flicker beat frequency alias favourably (`|2f_mains − n·fps|` small).
- *Video — rolling shutter*: per-row mean luminance gives an effective sample rate of
  `fps × rows`, far above the frame rate, which recovers ENF from ordinary video. This is the
  technique that makes video ENF work at all, and it is implemented.

**Matching**: normalised cross-correlation of the extracted series against a reference,
peak with sub-sample parabolic refinement, plus a permutation null over random reference
offsets to get a `p`-value. Output is a `TIME` evidence object with a window and that `p`.

**References — the honest constraint.** There is no free worldwide continuous ENF archive.
AeroLocate therefore supports three modes, and reports which one it used:

1. **User-supplied reference** (CSV or an audio recording from a known grid and time) — the
   accurate path, and the one the accuracy target is stated against.
2. **Open grid-operator APIs**, for the grids that genuinely publish free historical
   frequency: Great Britain (NESO), Nordic (Fingrid), Denmark (Energi Data Service). These
   are implemented as fetchers with a common interface so more can be added.
3. **Grid identification only** — nominal 50/60 Hz plus harmonic structure, yielding a
   `CATEGORICAL` region prior over country sets. No reference needed. This is what most
   inputs will actually get.

North America has no comparable free continuous archive known to this project; the module
says so rather than silently producing a meaningless match. **Accuracy target**: on a
recording with a known timestamp and a reference covering it, recover the time to within one
reference sample interval. Validated on synthetic data (§6) and on mode 2 where reachable.

### 4.3 Sun / shadow (Tier 1) — `analyzers/shadow.py`, `solar.py`

**Physics.** A vertical object of height `h` casting a shadow of length `L` on level ground
implies solar elevation `α = atan(h/L)`; the shadow azimuth is the sun's azimuth + 180°. From
the image alone, `h/L` is a ratio, so an *uncalibrated* photo still yields `α` if the object
is vertical and the ground level — no absolute scale needed. That is what makes this method
practical.

**Solar position** is implemented in-house, vectorised over `(lat, lon, t)` arrays, following
the NOAA/Meeus algorithm (accuracy ≈ 0.01°, far better than any shadow measurement). A
dependency-free vectorised implementation is required because fusion evaluates it at millions
of grid × time points; `pysolar`/`ephem` are scalar-oriented. Refraction is applied near the
horizon.

**Measurement.** Two paths:
- **User-marked** (default, reliable): two line segments per object — base→top and
  base→shadow-tip. Supported in the web UI by clicking, and on the CLI by `--shadow` triples.
- **Automatic** (opportunistic, flagged lower-confidence): shadow mask from a luminance +
  chromaticity test (shadows are darker *and* bluer under a clear sky), vertical structures
  from line segments near-parallel to the image's vertical vanishing direction, then pair each
  vertical base with the shadow region it touches. This is genuinely hard on arbitrary
  photos; it proposes candidates and never asserts.

**Output** is a `SURFACE` — `log_likelihood(lat, lon, t)` = a von-Mises-like penalty on the
azimuth residual plus a Gaussian on the elevation residual, with σ taken from the measurement
geometry (a short shadow has a badly conditioned elevation). Given a *time*, this constrains
location to a curve; given a *date*, it constrains (latitude, time-of-day); with two objects
at different times in one video, it pins both. It also works as a pure **chronolocator**: with
a known location it returns the time window.

### 4.4 Thunder + lightning (Tier 1) — `analyzers/thunder.py`

**Detection.** Thunder is a broadband impulsive transient with a characteristic
low-frequency-weighted spectrum and a long (seconds) decay. Detect with a spectral-flux onset
detector restricted to a low band, then score each onset on duration, spectral tilt and
rumble modulation to separate thunder from door slams and clipping.

**Matching.** The data source is **GOES-16/18 GLM** (Geostationary Lightning Mapper) L2
flash data on AWS Open Data — genuinely free, no credentials, no registration, covering the
Americas at ~20 s file granularity. EUMETSAT MTG-LI is stubbed behind the same interface for
Europe.

Two modes, in increasing strength:
- **Flash-to-bang** (strongest): if a video frame shows the flash and the audio has the
  thunder, the delay gives the range to that strike directly — `R = c·Δt`. One strike with a
  known position plus a range is a circle; two are a point pair. This is a genuine
  localisation, not just a consistency check.
- **Pattern matching** (audio only): the sequence of inter-thunder intervals is matched
  against the strike sequence a candidate observer would have heard, strikes converted to
  arrival times by `t + R/c` and gated by audibility (~25 km). Scored as a point-process
  likelihood with a permutation null.

Honest limits: GLM detects ~70–90 % of flashes and locates them to ~5–10 km; sound propagation
over 25 km is strongly refracted by wind and temperature gradients. So this module is a
powerful *region* discriminator and a weak *point* locator — exactly how its σ is set.

### 4.5 Visible aircraft / contrails (Tier 2) — `analyzers/aircraft_visual.py`

Detect aircraft (small high-contrast moving blobs against sky, tracked across frames) and
contrails (elongated bright linear structures via a steerable/Hessian ridge filter) in video
frames. A tracked aircraft gives a bearing-vs-time curve for the observer; matching that
against ADS-B tracks is the *visual* analogue of the Doppler match and uses the same day
index, so it is nearly free once Doppler has run. Requires camera orientation, which is
usually unknown — so the matched quantity is the *angular rate and track shape*, which is
orientation-invariant up to a rotation, rather than absolute bearing.

### 4.6 EXIF / metadata (Tier 2) — `analyzers/exif.py`

Images via Pillow + XMP; video via `ffprobe` (including the QuickTime
`com.apple.quicktime.location.ISO6709` atom that iPhones write, which is the most common
real-world video GPS source). Extracts GPS, timestamps (with the offset tags that disambiguate
local from UTC), camera make/model, altitude and compass direction.

A `POINT` proposal with a small σ, **and** a loud caveat in the report: metadata is trivially
forged, and a GPS tag agreeing with physical evidence is worth far more than a GPS tag alone.
Fusion gives it a deliberately finite weight so physical evidence can outvote it; a
disagreement between EXIF and physics is surfaced prominently rather than averaged away.

### 4.7 Night sky / celestial (Tier 2) — `analyzers/celestial.py`

- **Moon** (implemented): measured altitude/azimuth, or the illuminated fraction and limb
  angle, against ephemeris → constrains `(lat, lon, t)`. Phase alone is a decent *date*
  constraint and needs no orientation.
- **Star field** (optional extra): plate solving via a local `astrometry.net` install if
  present. A solved field gives the zenith direction and, with a time, the location; with a
  known location it gives the time. Shipped as an optional hook, not a dependency, because
  astrometry.net index files are gigabytes.

### 4.8 Weather / cloud (Tier 2) — `analyzers/weather.py`

A pure discriminator, and a cheap, surprisingly effective one. Estimate from the media:
cloud-cover fraction (sky segmentation + texture), precipitation presence, snow cover, and —
usefully — whether direct sun was present, which the shadow module already determines for
free. Score against **Open-Meteo's historical weather API**: free, no key, no registration,
hourly, global.

It cannot locate anything by itself, but it cheaply *eliminates* candidates: a crisp shadow in
a photo is incompatible with the overcast the archive reports at that place and hour. A
negative constraint applied to a few thousand surviving candidates is exactly what fusion
needs late in the pipeline.

### 4.9 Infrastructure & regional visual cues (Tier 2, semi-automatic) — `analyzers/visual_cues.py`

Honest scoping. A from-scratch "which country is this pole from" classifier without training
data is not credible, so this module implements the cues that *are* reliably automatable:

- **OCR → region**, the strongest automatable visual cue by a wide margin. Detect text, then:
  **script** (Latin/Cyrillic/Arabic/Han/Devanagari… → country sets), **language**, and
  high-information **patterns** — top-level domains, phone-number formats, postcode formats,
  currency symbols, street-type suffixes, licence-plate geometry and colour. A single visible
  `.pl` domain or a `+48` number is worth more than any pole-style classifier.
- **Driving side** from vehicle positions on a detected road, when a road is detectable.
- **Vegetation/biome** colour-texture statistics → a weak Köppen-zone prior.
- **Pluggable ONNX hook** for a geolocation embedding model if the user supplies one. The
  interface is defined and documented; no model is bundled, and the module reports
  `CATEGORICAL` region priors with explicitly wide uncertainty.

Output is always a `CATEGORICAL` region prior — a log-prior over countries/regions, converted
to a spatial field by fusion. Its job is to **prune**, not to locate.

### 4.10 Tier 3 — `analyzers/acoustics.py`

RT60 / reverberation estimation is implemented as a working, clearly-labelled research
module: Schroeder backward integration of the decay after a detected impulsive event, fitted
over −5 to −25 dB (T20, because real recordings rarely offer 60 dB of clean decay), per octave
band. It reports indoor/outdoor and a room-size class, carries **zero** weight in the spatial
fusion, and says in its own output that reverberation is not location evidence.

Two Tier-3 ideas are **not** implemented, deliberately:

- **PRNU sensor-noise fingerprinting.** It identifies a *device*, never a place. It would need
  reference images from a candidate camera to compare against, which is a different workflow
  from "here is one file, where was it taken?". Camera identity that *is* available for free —
  the make and model in metadata — is already reported as `DEVICE` evidence from the EXIF
  module, with zero fusion weight.
- **Background media recognition** (identifying a TV or radio broadcast). It needs a
  timestamped broadcast archive, and nobody publishes one freely.

---

## 5. Interfaces

### 5.1 CLI — one command

```bash
aerolocate run INPUT [--out DIR] [--day YYYY-MM-DD] [--bbox S N W E]
                     [--only doppler,enf] [--skip weather] [--enf-ref FILE]
                     [--shadow "x1,y1,x2,y2,x3,y3"] [--json] [--html]
```

`run` probes the input, decides which analyzers apply, runs them in dependency order
(§3, three passes), fuses, and writes `evidence.json`, `report.html` and a map. One command,
no required flags beyond the input. Subcommands expose each stage for debugging
(`aerolocate doppler detect`, `aerolocate enf extract`, `aerolocate fuse`, …), plus
`aerolocate doctor` (what is installed and reachable), `aerolocate synth` (generate test
data) and `aerolocate cache`.

### 5.2 Web UI

**FastAPI + server-rendered HTML with islands of vanilla JS** — no build step, no npm, no
node in the Docker image. Chosen over Streamlit/Gradio because the two most important
interactions are things neither does well: **clicking points on an image** to mark
shadow/object pairs, and **panning an interactive map with evidence overlays**. Leaflet +
MapLibre handle those directly.

Pages: upload → live analyzer progress (SSE) → spectrogram viewer with detected Doppler
curves overlaid → frame viewer with shadow/sky/text annotations → map with candidate markers,
a fused heatmap and per-module constraint overlays → the evidence table with the verdict and
its caveat.

---

## 6. Validation plan — and what is honestly claimable

Three tiers, because they carry very different evidential weight.

| Tier | What it proves | Status |
|---|---|---|
| **Analytic / unit** | The physics is implemented correctly: emission-time solver against a closed-form straight-line flyby; solar position against published NOAA values; geodesy round-trips; ENF estimator on a synthesised chirp of known frequency; fusion algebra and verdict `p` on constructed distributions | Runs offline in CI, no network, no media |
| **Synthetic end-to-end** | The *pipeline* recovers a known answer: render audio from real ADS-B tracks at a chosen observer (doppler-locate's `synth.py` approach) and check the search ranks it 1st; generate ENF-modulated audio from a reference series at a known offset; render a scene with a known sun position | The primary verifiable target of this project |
| **Known-answer real cases** | The method works on reality. Oyster Bay (`cases/oyster_bay.toml`), the North Fort Myers eagle cam, public ENF test recordings | Ships configured and runnable; **requires large downloads and third-party media, and is not claimed as re-measured until it has been run** |

The references are explicit that tier 3 is where methods die: doppler-locate could not
reproduce single-event mode from free data, and dopplertrack's third recording (Howell Wye) is
a documented *negative* — every pair of real flyovers puts the camera within 440 m and in the
top 6–32, yet none wins. AeroLocate ships that negative as a regression case, because a tool
that cannot reproduce a known failure cannot be trusted on a success.

**Fusion's own target** is stated as a measurement, not a claim: for each case, report the
area of the 95 % credible region for every single module and for the fusion, so the search-space
reduction is a number in the output.

---

## 7. Privacy, safety and the leakage surface

- **No user media leaves the machine.** No upload, no hash of media, no telemetry. The web UI
  binds to `127.0.0.1` by default and refuses a non-loopback bind without an explicit flag.
- **What *does* leave**: a UTC date and a bounding box (adsb.lol, GFS, GLM), map tile
  coordinates (OSM, if the map is used), a lat/lon + date (Open-Meteo), DEM tile indices (AWS).
  That is a real, if indirect, disclosure of *where you are searching* — documented
  explicitly, with `--offline` to forbid all of it and `--no-map-tiles` for the UI.
- **Responsible-use notice on every run**, in the CLI banner, the HTML report header and the
  JSON output. Not suppressible.
- **Analysis artifacts are kept out of git**, because the natural output of this tool is
  precise coordinates of real places. `.gitignore` excludes `evidence.json`, `report.html`,
  `truth.json`, `*.npz` and the whole `/out/` tree; `.gitattributes` marks the first two
  `-diff` so that if one is ever committed deliberately it has to be reviewed rather than
  skimmed.
- **Not implemented:** doppler-locate goes further and ships pre-commit and pre-push hooks
  that scan for coordinate pairs, home-directory paths and e-mail addresses — including in
  the text of screenshots, read with tesseract — and refuse the commit. That is the right
  model for a repository like this and is the obvious next hardening step; AeroLocate relies
  on ignore rules alone today, which catch whole files but not a coordinate pasted into a
  tracked one.

---

## 8. Technical decisions

| Decision | Reason |
|---|---|
| Python **≥ 3.12**, not 3.11 | `dopplertrack` requires `>=3.12`. Reusing it is worth more than one minor version of compatibility. |
| `uv` for dependency management | As specified; `uv.lock` committed for reproducibility. |
| Depend on `dopplertrack` (PyPI, MIT) | §1.4. Proven, released, tested, and validated at continental scale. |
| Re-implement doppler-locate's pieces portably | MIT but unpublished, Linux/CUDA/GTK-oriented. Attribution in `THIRD_PARTY.md`. |
| `polars` for tabular data, `pandas` only at the dopplertrack boundary | Faster and lower-memory on the ADS-B tables; pandas arrives transitively anyway. |
| **No CUDA** | doppler-locate's kernels are a cross-platform maintenance liability; dopplertrack reaches the same ranking on CPU. `numba` is an optional extra for the hot loops. |
| `imageio-ffmpeg` as a dependency | Guarantees an `ffmpeg` binary on every platform while still preferring a system `ffmpeg`. Removes the commonest install failure. |
| In-house vectorised solar ephemeris | Fusion needs `(lat, lon, t)` evaluated at millions of points; `pysolar`/`ephem` are scalar. 0.01° is far better than any shadow measurement. |
| `skyfield` optional, not required | Needed only for moon/planets; ships ephemeris downloads. |
| FastAPI + vanilla JS, no build step | Image-click annotation and map overlays are the point; Streamlit/Gradio fight both. No npm in Docker. |
| Process pools with `spawn` | doppler-locate's lesson: `fork` after FFT/numba threads is unsafe. |
| Content-addressed cache, write-then-rename | Concurrent workers must never read a partial file (dopplertrack's `terrain.py` pattern). |
| Every network client behind `data/` with an `--offline` kill switch | The leakage surface must be auditable in one directory. |

### Open questions, recorded rather than guessed

1. **North American ENF reference.** No free continuous archive is known to this project.
   Mode 3 (grid identification) is the fallback. If a source emerges, it is one fetcher class.
2. **GFS gain in AeroLocate.** doppler-locate measured a real improvement on one recording.
   Whether it changes the *ranking* at continental scale is unmeasured; the module is on by
   default but its contribution is reported separately so it can be judged.
3. **Fusion weights are hand-set priors, not learned.** There is no labelled multi-modal
   corpus to fit them on. They live in one documented config block, and the report shows each
   module's contribution to the winner so a user can see what drove the answer.
4. **Automatic shadow detection reliability** on arbitrary photos is unmeasured and expected
   to be the weakest automatic component. User-marked points are the default for a reason.
