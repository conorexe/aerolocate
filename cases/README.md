# Known-answer cases

Each case below has a published or constructible truth, so running it tells you something.
They are split by how much evidential weight they carry, because that differs enormously.

`VALIDATION.md` records which of these have actually been run and what came out.

---

## Tier 1 — synthetic, runs anywhere, no network

The only cases that are verified on every commit. Both generate media whose answer is known
exactly, so a failure is unambiguous.

### ENF timestamping

```bash
uv run aerolocate synth enf --out out/synth --duration 600 --nominal 50 --noise-db 10 --seed 3
```

```bash
uv run aerolocate enf extract out/synth/synthetic_enf.wav --ref out/synth/enf_reference.csv
```

**Expected:** nominal identified as 50 Hz; `media time 0` recovered to within a second of the
`true_start_unix` in `out/synth/truth.json`. Measured: **3 ms**, with `r = 0.994`.

### Flyover detection

```bash
uv run aerolocate synth doppler --out out/synth --duration 420 --seed 5
```

```bash
uv run aerolocate detect out/synth/synthetic_doppler.wav --detector matched --top 8
```

**Expected:** both passes in `out/synth/truth.json` detected, with `f0`, speed, CPA distance
and CPA time close to truth, and a relative fit residual under 1 %.

### Shadow geolocation, end to end

Exercised by `pytest tests/test_pipeline.py -k shadow`. Constructs a scene whose true
`(lat, lon, t)` is known, passes the pipeline nothing but a shadow mark and a timestamp, and
checks the fused peak and the credible-region area.

---

## Tier 2 — real media, free data, large downloads

These need third-party media and multi-gigabyte archive downloads, so they are **not** run in
CI and are **not** claimed as reproduced until `VALIDATION.md` says so.

### Oyster Bay, NY — the original challenge

The hour of audio from colsto's video, searched against every propeller flight over the
continental US on 2026-09-08 with no region given. Upstream `dopplertrack` reports the true
flight pair ranked **1st of 9,669**, best point **32 m** from truth, `p = 0.001`, in 18 minutes
on 16 threads after indexing.

```bash
yt-dlp -f bestaudio -o media/oyster.webm https://youtu.be/4CxVxuMVkMc
```

```bash
uv run aerolocate run media/oyster.webm --out out/oyster --day 2026-09-08 --bbox 24 50 -125 -66 --allow-bulk-download
```

Costs roughly 4 GB of streaming for the day index, which is then cached. `--allow-bulk-download`
is required: a tool should not start that on its own.

Notes that matter for interpreting the result:

- The recording is the 60–120 minute chunk of a two-hour original, so times quoted in the
  video are 3600 s ahead of times in this file.
- The video's **single-event** result cannot be reproduced from free data at all: the faint
  curve's aircraft is simply not in adsb.lol (it was in the author's paid Flightradar24 data,
  which has more receivers and MLAT). Both reference implementations hit this.

### North Fort Myers, FL — a 12-hour eagle cam

A public webcam stream with a known camera position, 2024-12-28. Upstream reports the truth
ranked 15th on two events and **1st** once further detected flyovers are included, 627 m from
truth, `p = 0.06`.

```bash
uv run aerolocate run "<stream URL>" --out out/eaglecam --day 2024-12-28 --bbox 24 50 -125 -66 --allow-bulk-download
```

### Howell Wye, Atlanta — a documented **negative**

A railway camera, searched the same way, where the method **fails**: every pair of real
flyovers puts the camera within 440 m and in the top 6–32 of tens of thousands of pairs, and
none wins, because the modelled curve of the true track has a kink the audio lacks and a
smoother track elsewhere fits better. The archived stream had also lost 107 s in the middle,
putting the extra flyovers on a different clock.

**This case is as important as the successes.** A tool that cannot reproduce a known failure
cannot be trusted on a known success, and the expected output here is a verdict of
`ambiguous` or `no match` — not a location.

---

## Tier 3 — cases that cannot be run with free data

Recorded so nobody wastes time on them.

- **Anything before 2023.** Free adsb.lol history starts in 2023. The 2017 HWNDU streams, a
  natural test, are out of reach — and only short clips of them survive anyway, none
  containing an aircraft Doppler curve.
- **Most archived webcams.** Of 31 streams checked upstream, many carry a *silent* audio
  track — an Opus bitrate near 3.6 kbit/s gives it away before downloading. AeroLocate warns
  about this from the stream metadata before fetching anything.
- **Low, slow aircraft in rural areas.** Free ADS-B coverage below a few thousand feet is
  sparse away from receivers. This, not the algorithm, is the binding constraint on the whole
  method.
- **North American ENF.** No free continuous grid-frequency archive is known to this project,
  so 60 Hz recordings cannot be ENF-timestamped without a user-supplied reference.

---

## Running a case of your own

```bash
uv run aerolocate doctor
```

Then, at minimum, give the input and a UTC day:

```bash
uv run aerolocate run media/clip.mp4 --out out/mycase --day 2026-09-08 --allow-bulk-download
```

Useful additions:

| Flag | Why |
|---|---|
| `--bbox S N W E` | restrict the search; a continental search is the expensive case |
| `--shadow bx,by,tx,ty,sx,sy[,north]` | mark an object and its shadow; far more reliable than the automatic detector |
| `--enf-ref FILE` | a grid-frequency reference, which turns ENF from a regional prior into a timestamp |
| `--point LAT LON` | score a location you already suspect — the cheapest possible check |
| `--offline` | forbid every network request, to see what can be concluded locally |
| `--detector both` | run both flyover detectors and merge; they fail differently |
