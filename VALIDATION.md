# Validation — what has actually been measured

The distinction this file exists to keep is between **measured here**, **inherited from
upstream**, and **not yet run**. Conflating those three is the main way a tool like this ends
up overstating itself.

Everything in the first table was produced by running this code on this machine. Nothing in
the third table is claimed as a result.

---

## 1. Measured here

### Solar and lunar ephemeris

Validated against published astronomy before anything was built on it. `tests/test_physics.py`.

| Check | Result |
|---|---|
| Declination at the solstices | +23.438° / −23.437° (true ±23.44°) |
| Solar-noon elevation = `90 − |lat − dec|`, five sites incl. southern hemisphere | error **< 1e-4°** |
| Equation of time, annual range | −14.23 to +16.49 min (textbook −14.2 / +16.5) |
| London 2026 solstice sunrise/sunset at −0.833° | 03:42:49 / 20:20:50 UTC vs published 03:43 / 20:21 — **11 s** |
| Polar day at 78 °N | correctly reports no sunrise |
| Lunar illuminated fraction at a known new / full moon | 0.0002 / 1.0000 |
| Synodic month from illumination peaks | 29.548 d (true 29.531 d, at 1 h sampling) |
| Lunar distance range over 60 days | 356–409 Mm (true perigee/apogee 356/407 Mm) |

### Doppler physics

| Check | Result |
|---|---|
| Closed-form emission time satisfies `u + R(u)/c = t − t_cpa` | residual **< 1e-6 s** |
| Ratio asymptotes → `c/(c∓v)` | within 0.2 % at ±4000 s |
| Ratio = 1 exactly at closest approach | exact to 1e-9 |
| Ratio monotone decreasing | holds over ±600 s |
| Minimum modelled range = the CPA distance | exact to 1e-6 |

### ENF extraction and matching — synthetic, known answer

14 cases: 50 and 60 Hz, durations 180–1200 s, SNR +20 to −5 dB, two seeds each. The reference
is an Ornstein–Uhlenbeck walk (σ 20 mHz, τ 60 s), which reproduces real grid autocorrelation;
white noise would make matching *easier* than reality.

| Metric | Result |
|---|---|
| Nominal frequency identified correctly | **14/14**, including at −5 dB SNR |
| Frame coverage | 100 % |
| Extraction error vs the true series | **≈ 2 mHz RMS** (the signal itself wanders ~20 mHz) |
| Correlation at the true alignment | **r = 0.993** |
| Recovered time of media sample zero | mean error **+1 ms**, max **28 ms**, RMS **14 ms** — against a 1 s reference |
| Unrelated reference, same statistics | r ≤ 0.70, **p = 0.15–0.50** → correctly rejected |
| True match | **p = 0.007–0.095** |

**The honest caveat on that p-value.** Grid frequency is strongly autocorrelated, so a
ten-minute query holds only about *ten independent samples*, and the best of thousands of
trial alignments of two smooth walks correlates at 0.6–0.7 by chance. The separation between
a true and a false match is therefore real but not wide in `p` — which is why acceptance
requires **both** `r ≥ 0.90` and `p < 0.10`, and why an earlier implementation that reported
"p = 0" for an unrelated reference was wrong (DECISIONS.md D10).

### Flyover detection — synthetic, known answer

Straight-line passes rendered with an exact emission-time solution, over pink noise at
−6 dB SNR, with 60 Hz mains hum present and 0.15 % propeller RPM wander. Three seeds × two
passes.

| Metric | Result |
|---|---|
| Passes found | **6/6** |
| `f0` error | ≤ 0.2 % on 5 of 6 |
| Speed error | ≤ 0.6 % on 5 of 6 |
| CPA distance error | ≤ 1.7 % on 5 of 6 |
| CPA time error | **≤ 0.1 s** on 5 of 6 |
| Relative fit residual, correct fits | **0.18–0.27 %** (upstream's "real ≤ 0.5 %") |
| Spurious high-confidence detections | 0 |
| Runtime | ~13 s per audio-minute, 8 workers |

The sixth pass was detected on its **second harmonic** (`f0` +103 %, CPA time correct to
0.4 s, speed and distance off by 13 % / 28 %) and was graded `medium`, not `high` — the known
failure mode `doppler-locate` documents, correctly downgraded rather than hidden.

### Shadow geometry

| Check | Result |
|---|---|
| Measured elevation and azimuth from a synthetic mark, 4 sites incl. southern hemisphere and 64 °N | exact to **1e-6°** |
| Support surface peak, elevation + azimuth, known time | within one grid cell of truth |
| Chronolocation window at a known point contains the truth | yes |
| Support is exactly zero when the sun is below the horizon | yes |
| Abstains (not penalises) when a hypothesis carries no time | yes |

**Constraint area, measured** — the number that matters, for a known instant:

| Measurement mode | 95 %-ish consistent area |
|---|---|
| Image-pixel ratio, elevation only | **10,900,000 km²** |
| Image-pixel ratio, elevation + azimuth | **1,580,000 km²** |
| Metre measurements, elevation only | **2,410,000 km²** |
| Metre measurements, elevation + azimuth | **133,000 km²** |
| Two metre marks, 3 h apart (video) | **58,000 km²** |

So an **uncalibrated photograph gives a region of order 10⁶ km², not a position.** That is the
honest headline for this module.

### Shadow + time, through the whole pipeline

Three sites, a single pixel-marked shadow with a north reference and an exact UTC time, 25 km
grid over a 50° × 70° box. `tests/test_pipeline.py`.

| Truth | Rank-1 distance | 95 % credible region |
|---|---|---|
| 40.713, −74.006 (2026-09-15) | **1.5 km** | 7.0 M km² of 31.8 M |
| 48.857, +2.352 (2026-05-02) | **22.1 km** | 7.9 M km² of 27.6 M |
| −33.870, +151.210 (2026-11-10) | **1.7 km** | 6.6 M km² of 34.8 M |

The verdict in all three is **`no match`**, and that is correct behaviour, not a failure: the
likelihood *peak* sits on the truth, but the surrounding region is millions of square
kilometres, so the winner does not stand out from the crowd of wrong answers. Peak accuracy
and credible region are different claims, and the verdict exists to stop the first being read
as the second.

### Fusion and the verdict

601 synthetic Doppler candidates over CONUS (truth separated by 4.4σ in score), plus an ENF
time window and a 60 Hz regional prior.

| | Result |
|---|---|
| Rank-1 distance from truth | **0.0 m** |
| Verdict | **located, p = 7.3e-14** |
| **Control: truth removed from the candidates** | **ambiguous (p = 0.41)** — correctly refuses |
| Reported candidates are distinct places (≥ 900 m apart) | yes |
| A crashing analyzer loses nothing else | yes |
| Credible region never exceeds the search area | yes |
| 274k hypotheses | 3.7 s |

**The control is the important row.** Every search returns a winner, so a tool that only
passes the positive case is indistinguishable from one that always claims success.

### Metadata (EXIF / container)

| Check | Result |
|---|---|
| GPS DMS → decimal degrees, altitude, heading | exact to 1e-4° |
| `GPSDateStamp`+`GPSTimeStamp` read as UTC | exact to 1 s |
| GPS time wins over a zoneless local timestamp that disagrees by 4 h | yes |
| `OffsetTimeOriginal` applied when there is no GPS time | 11:30 −04:00 → 15:30 UTC |
| Zoneless timestamp widens to the full ±14 h of possible offsets | yes |
| A 0,0 tag (camera with no fix) is rejected | yes |
| Camera identity recorded but given **zero** fusion weight | yes |
| **A forged GPS tag 3,000 km away loses to two agreeing physical modules** | yes — rank 1 within 2 km of the physical answer |

That last row is the arithmetic behind "metadata is trivially forged". Without a bound on its
contribution, a σ = 10 m Gaussian is worth about +26 log units against a global prior and
nothing can outvote it.

### The verdict refuses a degenerate null

A single point-like piece of evidence saturates every distant hypothesis at exactly its
exclusion floor, so the rivals tie *precisely*. An earlier version reported **"located,
p = 0"** for one unverified EXIF GPS tag with nothing corroborating it, because
`exp(-gap/0)` is a limit rather than a measurement.

| Case | Verdict |
|---|---|
| 200 rivals all scoring identically | **insufficient evidence** — "took only 1 distinct score" |
| 300 rivals with genuine spread, clear winner | **located**, p < 0.1 |
| Geotagged photo, end to end, nothing corroborating | **not** "located" |

### The web interface

14 tests, run in CI: routes, the SSE progress stream, the upload limit, the unsuppressible
notice in the page, and the **bind guard** — a non-loopback bind is refused for every one of
`0.0.0.0`, a LAN address and `::`, while all three loopback forms pass.

### Packaging, in CI

The Docker engine is not running on the development machine, so the image was never built
there. GitHub Actions does build it, and the result is a fact rather than a hope:

| Job | Result |
|---|---|
| `docker` — multi-stage build, then `docker run aerolocate:ci doctor` | **passes** |
| `slow` — the three detector end-to-end tests on Ubuntu | **passes** |
| `test` — lint, `doctor`, 135 tests on Ubuntu, Windows and macOS | **passes** |

The first CI run **failed**, and usefully. Eight `UP017` lint violations sat in
`src/aerolocate/data/` and were invisible locally for the same reason the package was nearly
left out of the first commit: ruff honours `.gitignore`, and a `data/` rule intended for a
downloads directory also matched the package, so `ruff check src tests` reported "All checks
passed" while walking past it entirely. `respect-gitignore = false` now prevents that.

### Test suite

138 tests. The fast suite (135) runs in **2 m 59 s**; the three `slow` detector end-to-end
tests add **5 m 25 s**. Everything is offline and synthetic with a known answer, so CI never touches
adsb.lol, GOES or any other archive. `ruff` is clean.

### Honest refusals, verified

Each of these is a test, because declining correctly is a feature:

- ENF-only evidence → **not** "located"; falls back to a region and says so.
- No UTC day → the Doppler module declines and explains that each candidate day costs ~4 GB.
- Pre-2023 media → declines, because free ADS-B history starts in 2023.
- `--offline` → every network module declines; nothing crashes.
- A bare image with no metadata → "insufficient evidence".
- A month-wide time window → **not** expanded into thirty ADS-B downloads.

---

## 2. Inherited from upstream, not re-measured here

AeroLocate's Doppler search **is** `dopplertrack`, so these are its published numbers, quoted
as its results and not as AeroLocate's:

| | Oyster Bay | eagle cam |
|---|---|---|
| Flights that day, CONUS | 35,427 | 13,046 |
| Flight pairs scored | 9,669 | 13,298 |
| Rank of the true pair, two events | **1** | 15 |
| Rank with further detected flyovers | 1 | **1** |
| Best point from truth | **32 m** | 627 m |
| Verdict | located (p = 0.001) | located (p = 0.06) |
| Wall time after indexing, 16 threads | 18 min | 6 min |

A third upstream recording (Howell Wye) is a documented **negative**: the method fails on it,
and `cases/README.md` keeps it as a regression case.

Also inherited, and adopted on upstream's measurement rather than ours:

- The confidence rule's calibration (real fits ≤ 0.5 % relative residual, junk ≥ 1.2 %) was
  tuned on one recording, so those grades are **optimistic**.
- Of twenty searches of audio with no right answer among the candidates, **two were still
  called "located"**. This is why `p < 0.1` is reported as a weak claim, in words, on every
  run.

---

## 3. Not run — and not claimed

| Case | Why not | What it needs |
|---|---|---|
| Oyster Bay, re-measured in AeroLocate | needs the 60-min recording plus ~4 GB of ADS-B | the media, and `--allow-bulk-download` |
| North Fort Myers eagle cam | same | same |
| Howell Wye negative | same | same |
| The GFS winds-aloft correction | **not implemented.** Specified in DESIGN.md §4.1; the search runs in still air, as `dopplertrack` does. Upstream measured a residual improvement on one recording (0.55 → 0.21 Hz) but not a change in *ranking* | GRIB2 decoding via `eccodes`, plus a real case |
| Thunder / GOES GLM, end to end | needs real media with thunder on a known day, plus `h5py` | a real case |
| Automatic shadow detection reliability | expected to be the weakest automatic component; user-marked points are the default for this reason | a labelled photo set |
| PRNU device fingerprinting | **not implemented** — it identifies a device, not a place, and needs reference images from a candidate camera | a different workflow |
| Background media (TV/radio) recognition | **not implemented** — needs a timestamped broadcast archive, which nobody publishes freely | such an archive |
| Weather consistency as a discriminator | implemented and unit-tested; its real-world discriminating power is unmeasured | real cases |
| OCR regional cues on real signage | needs `tesseract` and real imagery | a real case |
| Video ENF (rolling shutter and flicker) | implemented, not validated against a known-time video | a video with a known timestamp |
| Visible-aircraft trajectory matching | implemented as an orientation-invariant rate fit; never matched against ADS-B | a real case |

---

## Reproducing section 1

```bash
uv sync && uv run pytest -q
```

The fast suite is offline by construction — every case is synthetic with a known answer, so it
never touches adsb.lol, GOES or any other archive. `-m slow` adds the end-to-end detector
runs (a few minutes).
