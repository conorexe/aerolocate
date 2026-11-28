# Engineering decision log

Running log of decisions taken during implementation, with the reason and, where one exists,
the measurement that settled it. `DESIGN.md` holds the decisions taken *before* implementation.

---

## D1 — Depend on `dopplertrack` from PyPI rather than reimplement or vendor

`dopplertrack` 0.3.0 is published on PyPI under MIT with the exact pipeline that ranked the
Oyster Bay truth 1st of 9,669 flight pairs at 32 m. Reimplementing it would be strictly worse
code with none of the validation.

**Caveat found on inspection:** the PyPI 0.3.0 release predates three commits on `main`, two
of which matter — `verdict.py` (the null-distribution verdict) and the broadband-burst flag on
detected events. So `from dopplertrack import verdict` fails against the release.

Resolution: pin the released artifact and implement both missing pieces in AeroLocate.
The verdict had to be written here anyway (D2), and the burst flag is ~10 lines. Depending on
a moving `main` branch for a core dependency is not acceptable in a tool meant to be
reproducible. Recorded in `THIRD_PARTY.md`.

## D2 — The verdict generalises to spatial exclusion, and thinning is mandatory

`dopplertrack` excludes from its null distribution any flight pair sharing a flight with the
winner, because those carry part of the winner's signal. The multi-modal analogue is distance:
a hypothesis 300 m from the winner is the same answer with jitter.

A second correction was needed that upstream does not face. Fusion refines around proposals,
so the hypothesis set contains dense clusters; feeding those to the tail fit violates the
"independent draws" assumption the exponential-spacing argument rests on, and `p` comes out far
too small. The null is therefore thinned to one representative per exclusion radius.

The naive greedy thinning was quadratic and unusable at fusion's scale. It is now two stages:
snap to a lattice and keep the best per cell (pure numpy, one pass), then run the exact
distance test on the surviving per-cell maxima.

## D3 — Evidence returns bounded log-likelihood *ratios*, not penalties

**This was a genuine design bug, caught by the first smoke test.** The original contract had
every analyzer return a penalty (`<= 0`), with `0.0` meaning "no opinion". That is
self-defeating: a hypothesis **no module has an opinion about** scores exactly `0` and
therefore beats every hypothesis any module supports. The first fusion run picked a point in
the Pacific 4,053 km from the truth, with the explanation line reading "no module expressed an
opinion about the winner".

The convention is now: `0` = no information, `> 0` = positively supported, `< 0` = positively
contradicted. Evidence *raises* the likelihood where it agrees, so agreement outranks
ignorance.

Both bounds are finite, via `bounded_support(support, strength, exclusion)`. An unbounded
Gaussian log-likelihood lets one module dominate arbitrarily — a GPS tag at σ = 10 m is worth
about +26 log units against a global prior, which no amount of physics can outvote. Bounding
the contribution is how "metadata is trivially forged, so physics must be able to outvote it"
becomes arithmetic instead of a hope. It is the standard robust-mixture treatment: with some
probability the evidence is simply wrong.

**Measured after the fix** (601 synthetic Doppler candidates over CONUS, truth separated by
4.4σ in score, plus an ENF time window and a 60 Hz regional cue):

| | before | after |
|---|---|---|
| rank-1 distance from truth | 4,053 km | **0.0 m** |
| verdict | no match (p = 1) | **located (p = 7.3e-14)** |
| control: truth removed from candidates | — | **ambiguous (p = 0.41)** — correctly refuses |
| wall time, 274k hypotheses | ~300 s | **3.7 s** |

The control matters more than the success: the verdict declines to call a location when there
is no right answer among the candidates, which is the whole point of having one.

## D4 — Fusion spends its hypothesis budget on proposals first

The first implementation thinned the whole hypothesis set uniformly to fit the budget, which
deleted most of the *proposals* — the only hypotheses anyone had a reason to suggest — leaving
a search over background grid filler. That alone put rank 1 in the ocean.

Seeds (proposals plus a jitter cloud around each) are now never thinned. The time axis is
sized from the remaining budget, and grid filler takes what is left, coarsening itself and
saying so in the run notes.

## D5 — KD-tree for ranked-candidate scoring

`RankedPointsEvidence.log_likelihood` originally looped over candidates computing a haversine
against every hypothesis: a few hundred candidates × a few hundred thousand hypotheses is a
quarter of a billion trig-heavy evaluations per fusion pass, and it dominated run time by an
order of magnitude. It is now a bounded k-nearest query against a KD-tree in ECEF metres.

Only the 16 nearest candidates are examined, which is exact for practical purposes: at
σ = 200 m, a candidate 2 km away costs `exp(-50)`, which no achievable score difference
recovers.

## D6 — In-house vectorised solar ephemeris

Fusion evaluates the shadow constraint over the product of a hypothesis grid and a time grid.
`pysolar` / `ephem` are scalar-oriented and `astropy` is heavy; a numpy-vectorised NOAA/Meeus
implementation is a few dozen lines and takes arrays of any broadcastable shape.

**Validated** against known astronomy before anything was built on it:

| check | result |
|---|---|
| Declination at solstices | +23.438° / −23.437° (true ±23.44°) |
| Solar-noon elevation = 90 − \|lat − dec\|, four sites | error < 1e-4° |
| Equation-of-time annual range | −14.23 to +16.49 min (textbook −14.2 / +16.5) |
| London 2026 solstice sunrise/sunset at −0.833° | 03:42:49 / 20:20:50 UTC (published 03:43 / 20:21) |
| Moon illuminated fraction at a known new/full moon | 0.0002 / 1.0000 |
| Synodic month from illumination peaks | 29.548 d (true 29.531 d, at 1 h sampling) |

`daylight_window` defaults to *geometric* sunrise (sun centre on the true horizon), which is
the condition for a shadow to exist and therefore the right default here; it runs ~7 minutes
inside published sunrise times, and `OFFICIAL_SUNRISE_ELEV` reproduces those.

## D7 — `imageio-ffmpeg` as a hard dependency

The development machine had no `ffmpeg` and no `ffprobe`, which is exactly the state most
users will be in. `imageio-ffmpeg` ships a static binary as a wheel, so `uv sync` alone
guarantees a working decoder on every platform. A system `ffmpeg` is still preferred when
present. `ffprobe` is *not* bundled, so `probe()` degrades gracefully instead of failing.

## D8 — Deviations from the libraries named in the brief

| Named | Decision |
|---|---|
| `rasterio` | **Not used.** Elevation comes from AWS Terrain Tiles, which are terrarium-encoded PNGs read through Pillow. Pulling in GDAL for nothing would add the heaviest dependency in the stack. |
| `librosa` | **Not used.** Every DSP primitive needed here (high-resolution STFT, Hilbert phase, spectral flux, Viterbi ridge) is `scipy.signal` plus a few dozen lines. `librosa` pulls `numba`, `pooch` and `soxr`, and its STFT is no more accurate. |
| `pyproj` | **Not used.** Geodesy is a true ECEF rotation re-exported from `dopplertrack.geo`; two different ellipsoids in one process is the kind of bug that shows up as an unfindable 20 m bias. |
| `polars` *and* `pandas` | Both. `polars` for AeroLocate's own tables, `pandas` at the `dopplertrack` boundary, since its search returns `DataFrame`s. |
| Python ≥ 3.11 | **≥ 3.12**, because `dopplertrack` requires it. Reuse is worth one minor version. |
| CUDA (from `doppler-locate`) | **Not used.** Cross-platform maintenance liability; `dopplertrack` reaches the same ranking on 16 CPU threads. `numba` is an optional extra. |

## D9 — A fourth pipeline pass, for evidence that can only score a bounded set

Every discriminative module can be evaluated anywhere for free — solar position is
arithmetic — except weather, which needs a network lookup per location. It cannot be swept
over a hypothesis grid of a hundred thousand points, and one request per hypothesis would be
both impossibly slow and abusive to a free service.

So the pipeline has a **fourth pass** that runs *after* a first fusion, on that fusion's top
candidates only (`Hints.candidates`), and then fuses again. Open-Meteo accepts many
coordinates in one request, so the whole pass is one or two round trips.

This is a real architectural concession to a data-access constraint rather than a design
preference, and it is recorded as such. It also gives the fusion layer a clean extension
point: any future module that can only afford to score a shortlist declares `pass_no = 4`.

## D10 — The ENF p-value was meaningless, and a synthetic test caught it

The first implementation computed `p` as the fraction of other lags scoring at least as well
as the correlation peak. That is always about 0, because **the peak is the maximum of the set
it is being compared against.** An unrelated reference series scored `r = 0.75` with "p = 0".

The reason an unrelated series correlates that well is physical, not a bug: grid frequency is
strongly autocorrelated (the grid's inertia is tens of seconds), so a ten-minute query holds
only about *ten independent samples*, and the best of ten thousand trial alignments of two
smooth random walks is a good-looking fit by chance.

The fix is the same test the search verdict uses (D2): take the independent trial alignments —
local maxima at least half a query apart — fit an exponential to the upper tail of the losers,
and ask how unlikely the winner's **gap over the runner-up** is.

| | before | after |
|---|---|---|
| true match | r 0.994, "p = 0" | r 0.994, **p = 0.007–0.095** |
| unrelated reference | r 0.75, "p = 0" | r <= 0.70, **p = 0.15–0.50** |

Acceptance now requires **both** `r >= 0.90` and `p < 0.10`, because the separation in `p`
alone is real but not wide. The test asserts on acceptance rather than on `r`, since
asserting "an unrelated series must not correlate" would encode a false expectation about
autocorrelated signals.

## D11 — Hint time windows must seed the hypothesis space

**The worst bug found in this project.** A user-supplied `--day` or `--utc` lived only in
`Hints`, while `fusion.build_hypotheses` built its time axis from *evidence* alone. With no
evidence carrying a time window, every hypothesis came out with `t = nan`; the shadow module
— which cannot score a hypothesis that has no time — abstained everywhere; and the pipeline
returned a confident-looking answer **3,678 km from a known truth.**

`build_hypotheses` and `fuse` now take `time_windows` explicitly, and the pipeline passes
`hints.time_windows`. These seed the hypothesis *space* and deliberately **score nothing**:
the search space and the likelihood are different things, and conflating them would let an
assumption masquerade as a measurement.

**Measured after the fix** — one pixel-marked shadow plus an exact time, 25 km grid over a
50° x 70° box:

| Truth | Rank-1 distance | 95 % credible region |
|---|---|---|
| 40.713, −74.006 | **1.5 km** | 7.0 M km² of 31.8 M |
| 48.857, +2.352 | **22.1 km** | 7.9 M km² of 27.6 M |
| −33.870, +151.210 | **1.7 km** | 6.6 M km² of 34.8 M |

The verdict in all three is `no match`, and that is correct: the likelihood *peak* is on the
truth, but the surrounding region is millions of square kilometres, so the winner does not
stand out from the crowd of wrong answers. Peak accuracy and credible region are different
claims; the verdict exists to stop the first being read as the second.

## D12 — Spatial resolution is spent before temporal resolution

Two related corrections, both found by watching a real run coarsen a global grid to 15,000 km
cells:

1. **The time axis is sized last.** Sizing it first meant a 10-minute ENF window at 1 s steps
   took 600 of the 400,000 hypotheses *per grid point*, coarsening a global grid 300x.
2. **A minimum time step of 10 s**, derived from the physics rather than chosen: within 10 s
   the sun moves 0.04°, far below any shadow measurement's uncertainty; the moon moves less;
   archived weather is hourly; and thunder matching tolerates 12 s of acoustic refraction
   anyway. A 2-minute window at 1 s steps asked for 121 candidate times for a constraint that
   is identical across all of them.

Further, evidence now declares `couples_time`. When **nothing** scores position and time
jointly — an ENF match fixes time, a GPS tag fixes place, neither couples them — the time axis
collapses to one representative instant and the whole budget goes to spatial detail. Getting
the flag wrong costs resolution, never correctness, so the default is the conservative one.

## D13 — Check the cheap gate before the expensive stage

Flyover detection is the most expensive stage in the tool: a grid search plus Nelder–Mead
curve fitting, minutes of work. The Doppler analyzer ran it and *then* discovered it had no
UTC day to search against — so a run with no day spent five minutes to produce a one-line
refusal, and the test suite appeared to hang.

The day gate now lives in `applicable()`, which is contractually cheap. A run that cannot
search declines in milliseconds and points at `aerolocate detect`, which finds flyovers
without needing any flight data.

Detection also now uses **one** harmonic (`dopplertrack`'s own default) rather than two. The
coarse grid search costs a factor per harmonic, and scoring — where the second harmonic
genuinely helps — still uses two.

Measured: the affected tests went from timing out past 300 s to **2–10 s**.

## D15 — The web interface is tested, including its safety property

`starlette`'s `TestClient` needs `httpx2`, added as a dev dependency so the interface is
covered in CI rather than only by hand. Fourteen tests cover the routes, the SSE progress
stream, the upload limit, the unsuppressible notice in the page, and the **bind guard** —
that a non-loopback bind is refused. The guard gets a test because it is a safety property,
not a feature: this interface infers where people were, and exposing it on a network should
take a deliberate act.

Two FastAPI details cost time and are worth recording:

- With `from __future__ import annotations` every annotation is a string, and FastAPI resolves
  an endpoint's forward references against the **module** namespace. An `UploadFile` imported
  inside the app factory raises "is not fully defined" at request time, not at import.
- An optional upload declared as a bare `UploadFile | None = None` alongside `Form` fields
  makes FastAPI reject the whole request with 422. It needs an explicit `File(None)`.

## D14 — Other corrections worth recording

- **`np.savez` appends `.npz`.** The cache's write-then-rename used a temporary named
  `x.npz.1234.part`, so `np.savez` wrote `x.npz.1234.part.npz` and the rename failed on a
  missing file. The marker now goes *before* the suffix.
- **The ridge residual must only use frames where the ridge means something.** Comparing the
  fitted curve against the Viterbi ridge across a whole fit window reported 12 % relative
  residual on a *perfectly recovered* synthetic pass — the tracer necessarily returns a path
  for every frame, including the long quiet stretches either side of the pass, and those
  dominated the RMS. Restricting to frames at least 3 dB bright and within ±1.5 tau of the
  CPA brought correct fits to **0.18–0.27 %**, matching upstream's "real <= 0.5 %".
- **FFT reuse in the matched filter.** Calling `oaconvolve` once per template re-transforms
  the *image* 108 times, and the image is three orders of magnitude larger than the kernel.
  Transforming it once and reusing it across the bank made that stage 15x faster.
- **The refit pool.** Twelve sequential curve fits were 174 s of a 180 s detector run against
  5 s for the whole 108-template correlation, so the fits run in a `spawn` pool, each worker
  receiving only the small spectrogram crop it needs. `doppler-locate` reached the same
  conclusion from the same measurement.
- **`burst_fraction` has an arithmetic ceiling.** It measures the share of the ±90 s window
  around the CPA that is bursty, so a 60 s burst can reach at most 0.33 however perfectly it
  is detected. The original `MAX_BURST = 0.35` therefore could never fire; it is now 0.2, and
  the test asserts against the ceiling rather than an unreachable number.
- **Reported candidates are thinned.** Fusion deliberately evaluates dense clusters around
  each proposal, and purely temporal evidence ties across a whole grid, so an unthinned table
  showed ten identical rows — which reads as ten independent findings.
- **The credible region is clamped to the search area.** The hypothesis set is not a uniform
  lattice, so an inferred cell area can overshoot; without the clamp the tool reported a
  region larger than the Earth.
- **A stray `del solar`** survived an edit in `cmd_shadow` and would have crashed
  `aerolocate shadow` on every invocation. `ruff`'s F821 caught it; the lint step is in CI
  for exactly this reason.
