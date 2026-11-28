# AeroLocate

Multi-modal geolocation and chronolocation of photos, video and audio from physical signals
left in the media itself — aircraft Doppler curves below the threshold of hearing, mains hum,
shadow angles, thunder, and the sky.

> ## Responsible use
>
> This tool exists because ambient physical signals leak where and when a recording was made.
> Use it on **your own media**, on **consenting subjects**, on **public verification
> challenges**, or in **authorised** journalism, forensics and research.
>
> **Do not use it to locate people who have not chosen to share where they are.**
>
> Every run prints this notice. It is not suppressible.

---

## What it does

| Module | Signal | What it yields | Tier |
|---|---|---|---|
| `doppler` | Propeller blade-pass tones (60–400 Hz), usually inaudible, swept by the aircraft's motion | Ranked **locations** matched against historical ADS-B | 1 |
| `enf` | Mains hum in audio; light flicker or rolling-shutter alias in video | Recording **time**, often to the second; grid identity | 1 |
| `shadow` | Shadow length and direction of vertical objects | **Latitude × time** constraint surface; works as a pure chronolocator | 1 |
| `thunder` | Thunder transients, and flash-to-bang if the flash is on camera | **Range** to located strikes (GOES GLM) | 1 |
| `exif` | File metadata | A **point**, treated with suspicion — metadata is trivially forged | 2 |
| `celestial` | Moon altitude/azimuth, phase | Location + time | 2 |
| `weather` | Cloud cover, precipitation, direct sun | **Eliminates** candidates against archived weather | 2 |
| `visual_cues` | OCR text (script, language, domains, phone and postcode formats), driving side, biome | Country/region **prior** that prunes the search | 2 |
| `aircraft_visual` | Aircraft and contrails tracked across frames | Trajectory match against ADS-B | 2 |
| `acoustics` | Reverberation (RT60) | Indoor/outdoor, room-size class | 3 |

A **fusion layer** combines them into one ranked list with a calibrated verdict:
`located`, `ambiguous` or `insufficient evidence`.

Read [DESIGN.md](DESIGN.md) for the architecture, the physics, and every engineering decision
with its reason. [DECISIONS.md](DECISIONS.md) is the running log — including the bugs that
were found and what they cost.

## What has actually been measured

[VALIDATION.md](VALIDATION.md) keeps three things apart: **measured here**, **inherited from
upstream**, and **not yet run**. The highlights of the first:

| | Result |
|---|---|
| Solar-noon elevation against the closed form, five sites | error **< 1e-4°** |
| Published sunrise/sunset, London 2026 solstice | **11 s** |
| ENF: recovered time of media sample zero, 14 synthetic cases | **14 ms RMS** against a 1 s reference |
| ENF: nominal 50/60 Hz identified | **14/14**, down to −5 dB SNR |
| ENF: unrelated reference | correctly rejected (p 0.15–0.50 vs 0.007–0.095) |
| Flyover detection on synthetic passes | **6/6**, CPA time ≤ 0.1 s, residual 0.18–0.27 % |
| Shadow + exact time, through the pipeline | rank 1 **1.5–22 km** from truth |
| Fusion with the truth among 601 candidates | rank 1 **0.0 m**, located, p = 7.3e-14 |
| **Control: truth removed** | **ambiguous** — correctly refuses to claim a location |
| Test suite | **138 tests**, all offline and synthetic with known answers |

The control row matters more than the successes. Every search returns a winner, so a tool
that only passes the positive case is indistinguishable from one that always claims success.

**Not re-measured here:** the Oyster Bay result. AeroLocate's Doppler search *is*
`dopplertrack`, so its published numbers (truth ranked 1st of 9,669, 32 m from truth,
p = 0.001) are quoted as **its** results. Reproducing them needs the recording plus a ~4 GB
ADS-B download; `cases/README.md` ships the command.

## Quick start

```bash
uv sync
uv run aerolocate doctor
```

```bash
uv run aerolocate run recording.mp4 --out out/case1
```

That probes the input, runs every applicable analyzer in dependency order, fuses the evidence
and writes `evidence.json`, `report.html` and a map.

The web UI — upload, live progress, click-to-mark shadows, an interactive map:

```bash
uv run aerolocate web
```

Try it with no media at all. These generate synthetic cases with exactly known answers:

```bash
uv run aerolocate synth enf --out out/synth && uv run aerolocate enf extract out/synth/synthetic_enf.wav --ref out/synth/enf_reference.csv
```

```bash
uv run aerolocate synth doppler --out out/synth && uv run aerolocate detect out/synth/synthetic_doppler.wav --detector matched
```

Docker:

```bash
docker compose up web
```

### Other commands

| Command | What it does |
|---|---|
| `aerolocate run INPUT` | the whole pipeline |
| `aerolocate doctor` | what is installed, reachable and cached |
| `aerolocate detect INPUT` | find aircraft Doppler curves, **no flight data needed** |
| `aerolocate enf extract INPUT --ref FILE` | extract and match mains hum |
| `aerolocate shadow --shadow bx,by,tx,ty,sx,sy` | reduce a marked shadow to solar angles |
| `aerolocate synth doppler\|enf` | generate test data with a known answer |
| `aerolocate cache --info\|--clear` | manage the on-disk cache |

## Credit and prior work

AeroLocate's Doppler module is not a new implementation. It **depends on
[`dopplertrack`](https://github.com/mjshiggins/dopplertrack)** (MIT, on PyPI), which validated
the technique at continental scale: on the Oyster Bay challenge recording it ranked the true
flight pair 1st of 9,669, placing the camera 32 m from truth with no region given.

The technique was popularised by colsto's video
["I discovered a sound that leaks your exact location"](https://www.youtube.com/watch?v=UytYrhYLOKI),
which released no code. Two independent open reimplementations followed and reached the same
answer, which is the strongest available evidence that the method is sound:

- [`mjshiggins/dopplertrack`](https://github.com/mjshiggins/dopplertrack) — pairs-first
  continental search, and the statistical **verdict** that makes the output honest.
- [`digitalis-p/doppler-locate`](https://github.com/digitalis-p/doppler-locate) — winds and
  temperature **aloft** (GFS), the log-frequency **matched-filter detector**, and the
  residual-based confidence rule.

See [THIRD_PARTY.md](THIRD_PARTY.md) for licences and exactly what is reused versus
re-implemented.

## Honest limits

- **Most inputs cannot be located.** "Insufficient evidence" is the expected answer and is a
  first-class output, not a failure.
- **Doppler needs to know the UTC day** (a continental search costs a ~4 GB ADS-B download per
  day) and **free ADS-B history starts in 2023**. Low, slow aircraft are often missing from
  free data entirely — that is the binding constraint, not the algorithm.
- **ENF gives time, not position**, except coarsely through grid identity. There is no free
  worldwide continuous ENF archive; North America has no known free continuous source, so the
  module falls back to grid identification and says so.
- **A margin is not a confidence.** Every search returns a winner, including a search over a
  region that cannot contain the answer. Hence the null-distribution verdict — and even
  `p < 0.1` is a weak claim (upstream measured 2 of 20 no-answer searches still called
  "located").
- **Fusion weights are hand-set priors, not learned.** There is no labelled multi-modal corpus
  to fit them on. The report shows each module's contribution to the winner so you can see
  what drove the answer.

## Privacy

No user media ever leaves your machine — no upload, no hash of media, no telemetry.

What *does* leave, when the relevant module runs: a UTC date and bounding box (adsb.lol, GFS,
GOES GLM), a lat/lon and date (Open-Meteo), DEM tile indices (AWS), and map tiles (OSM, only
if you open the map). **That is an indirect disclosure of where you are searching.** Use
`--offline` to forbid all network access and `--no-map-tiles` in the UI.

The web UI binds to `127.0.0.1` and refuses a non-loopback bind without an explicit flag.

## Licence

MIT. Data fetched at run time keeps its own licence: adsb.lol is ODbL, OpenStreetMap is ODbL,
GOES GLM and GFS are US public domain, Open-Meteo is free for non-commercial use.
