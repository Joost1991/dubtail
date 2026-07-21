# Dubtail

Slot a dub or commentary track neatly into a reference video — like a dovetail joint.

You have two recordings of the same thing: a high-quality source, and a second
version carrying the audio you actually want (a Dutch dub, a local commentary
feed). They are never cut identically. Intros differ, ad breaks land in
different places, the outro is replaced, and sometimes the whole thing runs
4% fast because it went through a PAL conversion. Lining the two up once, at
one point, does not work — after the first ad break you are out of sync again.

Dubtail figures out **which piece of dub audio belongs where** in the
reference, places each piece at its own offset, and hands you a ready-to-play
MKV with both audio tracks and proper metadata.

```
python3 dubtail.py "episode.dub.mkv" "episode.reference.mkv"
```

## What it handles

- **Different cuts** — intros, ad breaks, outros, and micro-trims of a few
  frames mid-episode. Each stretch gets its own measured offset.
- **Different voices** — matching runs on shared music and sound effects, not
  on the dialogue, so a Dutch voice cast is no obstacle.
- **Speed differences** — PAL speedup (25/23.976) and friends are detected
  automatically and corrected pitch-accurately, including non-standard factors.
- **Different masters** — 4:3 center-crop next to 16:9, station watermarks,
  re-timed credit rolls, localised title cards.
- **Material that only exists on one side** — a Dutch bumper, an English-only
  logo, a post-race studio segment. It is dropped or left silent, and reported.
- **Sports broadcasts** — where the commentary feed has ad breaks cut out of
  it and the audio (two hours of engine noise) is useless for matching.

## Tested on

Real source pairs, all numbers from actual runs of the current code. "Windows
within 50ms" is Dubtail's own verification: the finished track correlated back
against the reference, counting only windows it can judge confidently and
excluding stretches filled from the reference. 50ms is roughly one video
frame — below that, nothing is perceptible.

| Source pair | Dub | Reference | Result |
| --- | --- | --- | --- |
| **The Wild Thornberrys** S03E02 | 960×540, 25fps | 1080p AV1, 29.97fps, 23:37 | 6 segments · 130/130 within 50ms |
| **Batman: The Brave and the Bold** S01E01 | 640×480 (4:3, CN watermark), 25fps | 1080p BluRay x265, 23.976fps, 22:58 | PAL +4.271% · 7 segments · 156/159 |
| **Ben 10** S01E01 | 720p, 23.976fps, two audio streams | 1080p HMAX WEB-DL, 29.97fps, 23:22 | 3 segments · 142/142 |
| **Total Drama All Stars** S05E01 | 640×360, 25fps, tagged `dut` | 1080p Netflix WEB-DL, 23.976fps, 21:24 | PAL +4.271% · 2 segments · 114/114 |
| **F1 1999, Spanish GP** | RTL-5 commentary, 720×578, 25fps, 2:08 | FX world feed, 320×240, 25fps | `--match video` · 13 segments · 106/106 |

What each pair exercised:

- **Thornberrys** — 25fps dub against a 29.97fps reference that turned out to
  need *no* speed correction. Ad-break jumps of ~1s and ~2.3s, a 42ms trim in
  the tail, a Dutch bumper dropped from the head, and re-timed closing credits:
  the same music under different names on screen, which the audio evidence
  protects from being cut away.
- **Batman** — the hard one. PAL speedup, a 4:3 center-crop master with a
  station watermark against a 16:9 BluRay, and 42s of eyecatchers and outro
  that exist only on the reference side (filled from it with `--fill`).
- **Ben 10** — a dub file carrying both English and Dutch audio; the Dutch
  stream is picked on its language tag. Ad-break cuts differing by only
  130–260ms, where video arbitration rejected two audio-proposed jumps as
  phantoms and confirmed the real ones.
- **Total Drama** — PAL speedup plus a `dut` language tag, and 29.5s of
  Netflix credits absent from the Dutch master. One genuine 86ms step at 4:44
  that the frames cannot see but the audio needs — the case that taught the
  frame vote to only ever reject on clear evidence.
- **F1** — two hours of commentary against a clean FX feed, with roughly 11
  minutes cut out of the broadcast across the ad breaks (offsets climbing from
  −17s to +659s). Engine noise is useless for matching, so this runs on video.
  15 replay and post-race-analysis segments were rejected by the chronology
  filter, and a constant −159ms AV-sync difference between the sources was
  measured and corrected.

## Requirements

- `ffmpeg` and `ffprobe` on your `PATH`
- Python 3.8+ with `numpy` and `scipy`

```bash
brew install ffmpeg                  # macOS (apt install ffmpeg on Debian)
pip install -r requirements.txt
```

Or in a virtual environment, to keep it out of your system Python:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python dubtail.py "episode.dub.mkv" "episode.reference.mkv"
```

## Usage

### Series and films

```bash
python3 dubtail.py "S01E01.dub.mkv" "S01E01.1080p.mkv"
```

Produces `S01E01.1080p.nld-sync.mkv` — the original file with the synced dub
added as an extra audio track — plus a JSON report next to it. The output is
named after `--dub-lang`, so `--dub-lang deu` gives `…deu-sync.mkv`.

### Sports and live broadcasts

The commentary feed has its ad breaks cut out, so the offset grows through the
race. Engine noise is too monotonous to match on, so match on the video
instead, and fill the ad-break gaps with the clean FX audio:

```bash
python3 dubtail.py --match video --fill \
  --dub-title "RTL5 (Olav Mol - Allard Kalff)" --dub-lang nld \
  --ref-title "FX" --ref-lang zxx \
  "race.commentary.mkv" "race.fx.mkv"
```

### Just the audio track

```bash
python3 dubtail.py -o synced.ac3 "episode.dub.mkv" "episode.reference.mkv"
```

## Options

| Option | Meaning |
| --- | --- |
| `-o, --output` | `.mkv` (reference + dub muxed, default) or `.ac3` (dub track only) |
| `--match {audio,video}` | Matching signal. `audio` (default) for anything with a soundtrack; `video` for sports, where both sources share a world feed |
| `--fill` | Fill stretches without dub audio (bumpers, eyecatchers, outro, ad breaks) with the reference audio, level-matched |
| `--drop-ads` | Detect picture-in-picture ad breaks — where the broadcast shrinks the race into a corner and plays a commercial over the rest — and fill them from the reference instead of placing the dub's ad audio. Needs `--fill` |
| `--dub-title` | Track name for the dub, e.g. `"ITV (Murray Walker - Martin Brundle)"`. Default: the language's own name (`nld` → `Nederlands`) |
| `--dub-lang` | Language code for the dub (ISO 639-2), default `nld`. Does three jobs — see below |
| `--ref-title` | Track name for the reference audio, e.g. `"FX"` |
| `--ref-lang` | Language code for the reference audio, e.g. `zxx` (no linguistic content) |
| `--dub-track` | Audio stream index in the dub file. Default: the stream matching `--dub-lang`, otherwise the first |
| `--ref-track` | Audio stream index in the reference file. Default: the stream matching `--ref-lang`, otherwise a clean effects feed (`zxx`/`cfx`) if there is one, otherwise the first |
| `--speed` | Force the speed factor, e.g. `1.042709`. Default: detect automatically |
| `-b, --bitrate` | AC3 bitrate, default `384k` |
| `--report` | Path for the JSON report |

The `--dub-*` and `--ref-*` flags accept any language — the names are about
role, not nationality. The older `--nl-*` / `--en-*` spellings still work.

`--ref-lang` mirrors `--dub-lang` on the reference side: it picks the stream,
names the track, and tags it. A sports reference often carries the
broadcaster's English commentary next to the clean world feed, and it is the
FX feed dubtail wants — both to match on and to `--fill` the ad breaks with,
since commentary there would put a second voice under the dub. So a stream
tagged `zxx` (no linguistic content) or `cfx` (clean effects, the spelling
sports rips use) is picked automatically when present; the two codes are
treated as the same thing. `--ref-lang eng` overrides that, `--ref-track 1`
overrides everything.

`--dub-lang` drives three things at once:

1. **Stream selection.** If the dub file carries several audio streams (some
   do: original + dub), the one tagged with that language is picked. All ISO
   639 spellings of the same language are treated as equal, so `--dub-lang nld`
   also finds a stream tagged `dut` or `nl`.
2. **Output naming.** `--dub-lang deu` writes `<reference>.deu-sync.mkv`.
3. **Track metadata** on the muxed result. Without `--dub-title` the track is
   named after the language itself — `nld` → `Nederlands`, `eng` → `English`,
   `deu` → `Deutsch`, `jpn` → `日本語`. For a code with no known name (such as
   `zxx`, no linguistic content) no title is written and the player decides.

So for a German dub, `--dub-lang deu` is all you need:

```bash
python3 dubtail.py --dub-lang deu "folge.dub.mkv" "episode.1080p.mkv"
```

## How it works

1. **Extract** mono 16kHz audio from both files.
2. **Build a matching signal.** For audio matching this is an onset envelope
   restricted to the music band (0–250Hz and 3.5–8kHz), which skips the speech
   range so different voices do not pollute the correlation. For video matching
   it is a motion envelope: the mean frame-to-frame difference, where shot cuts
   act as a fingerprint.
3. **Correlate** a sliding window of the dub against the whole reference. The
   result is an offset curve: where does each moment of dub audio live in the
   reference?
4. **Detect speed.** If no window matches at all, the sources probably run at
   different speeds. Candidate factors are derived from common frame rates and
   the actual fps ratio of the pair, backed by a continuous grid scan for
   non-standard factors. The winner is applied with `atempo`, then a regression
   removes any residual drift.
5. **Segment.** The offset curve is a staircase: long plateaus (the episode)
   with jumps where the cuts differ. Plateaus are found first, then a
   change-point pass inside each one catches micro-trims down to ~40ms.
6. **Arbitrate with video.** Audio envelopes produce convincing phantom jumps
   in dialogue-heavy stretches. Every jump ≥80ms must be confirmed by motion
   correlation of the actual frames, measured on both sides of the boundary so
   a constant AV-sync offset cancels out. Unconfirmed jumps are merged away.
   When the motion is too quiet to measure, a head-to-head frame vote runs
   instead: a segment whose own frames prefer its neighbour's offset is a
   phantom. That vote can only reject, never confirm, and only on a clear
   margin — a tie proves nothing, because two frames apart in a slow scene
   look identical while the audio underneath may still need the shift.
7. **Filter for chronology.** In a source where material was only ever cut
   *out*, the offset can only grow. Replays and post-race analysis match real
   footage at impossible offsets; a weighted longest-chain pass drops them.
8. **Place the edges.** Around each boundary, 0.2s slots are scored for three
   hypotheses — belongs to A, silence, belongs to B — using image similarity
   and audio correlation, and the optimal pair of cut points is chosen. Image
   evidence catches bumpers over silence; audio evidence protects localised
   picture on a shared soundtrack (re-timed credits, title cards). The two cut
   points are forced at least the offset jump apart: a positive jump means the
   reference holds material the dub lacks, and closing that gap would make the
   next segment rewind into audio the previous one already played — the same
   words twice.
   - **Ad breaks** (`--drop-ads`). Some broadcasts do not cut to a full-screen
     commercial — they shrink the race into a corner and play the ad over the
     rest. The video keeps tracking that corner, so segmentation sees no jump
     and places the dub's audio straight through; but that audio is the
     commercial, and nothing above can tell, because nothing is *misplaced* —
     the wrong thing is in the right spot. Two signals catch it. The dub's bass
     onsets (engine rumble) stop matching the FX feed's, since an ad shares no
     sound with the race — but a genuinely quiet moment, a safety car with the
     pack gone, looks the same, so bass alone would flag real race. The frames
     decide: over an ad the dub picture is the commercial and does not match
     the reference; over a quiet moment it is still the race and does. Only
     where both agree is the stretch carved out and filled from the FX feed.
9. **Render and mux.** The dub is decoded at full quality, placed segment by
   segment with short fades, optionally gap-filled, encoded to AC3 and muxed
   alongside the untouched original streams.
10. **Verify.** The rendered track is correlated back against the reference.
    Residuals should be near zero; gap-filled stretches are excluded from the
    statistic because copied audio matches itself by definition.

## The report

Every run writes a JSON report next to the output:

```json
{
  "dub_lang": "nld",
  "dub_title": "RTL5 (Olav Mol - Allard Kalff)",
  "speed_factor": 1.042709,
  "atempo_applied": 0.959041,
  "segments": [{"ref_start": 5.84, "ref_end": 153.24, "offset": 5.84}],
  "dub_dropped": [[0.0, 5.04]],
  "ref_silent": [[1350.29, 1378.02]],
  "filled_from_ref": true,
  "fill_gain": 1.15,
  "verify_windows_ok": 104,
  "verify_windows_total": 104,
  "verify_anomalies": []
}
```

- `segments` — where each piece of dub audio landed, on the reference timeline.
- `dub_dropped` — dub material with no counterpart in the reference (bumpers,
  leaders, studio segments). A few seconds around intro/breaks/outro is normal;
  a large block mid-episode is worth a look.
- `ref_silent` — reference stretches with no dub audio. Silent unless `--fill`.
- `verify_windows_ok` / `_total` — how many verification windows landed within
  50ms. Anything below one video frame (~40ms) is inaudible.

- `overlaps_corrected` — dub overlaps the guard pulled apart before render
  (normal: a positive offset jump left the boundary optimiser a tie to break).
- `dub_overlaps_remaining` — must be empty. Anything here means a stretch
  plays twice and is a bug worth reporting.

The residual test above only asks whether audio sits at the right place, not
whether a stretch got rendered twice or dropped. A separate continuity guard
covers that: it runs on the final plan (after per-segment AV-sync shifts) and
enforces that consecutive dub ranges never overlap, so the same words cannot
render twice. The run prints one of `dub audio rendered once`, `boundary
overlap(s) corrected`, or a loud `WARNING`.

- `interleave_lag_mb` — how far each audio track sits from the picture *in the
  file*, not on the timeline. Normal is a fraction of a megabyte. A player
  reads forward and keeps a small window in memory, so audio written far from
  its picture stutters or falls silent — while ffmpeg, which seeks at will,
  measures it as perfect. Both tests above pass on such a file, which is why
  this one exists: it reads the finished mux back. Above 50MB the run warns.
- `ad_breaks` — picture-in-picture ad windows found with `--drop-ads` and
  filled from the reference. Empty unless the flag is set and the broadcast
  overlays commercials on a shrunken race.

## Reading the console output

```
[3/6] speed difference +4.271% (probe, top-3 {1.04271: 8.5, 1.04167: 8.4}) -> atempo=0.959041
[4/6] 5 coarse segment(s), fine analysis on micro-cuts...
      aspect ratios 1.33 vs 1.78 -> comparing at 1.33 (center-crop)
      video confirms jump +0.969s (measured +1.018s)
      video rejects jump -0.118s (measured +0.000s) -> merged
      chronology filter: segment REF 5054-5088s (offset -2019.4s) rejected — replay/recap
[6/6] verifying... (filled stretches excluded)
      155/158 reliable windows within 50ms (max residual 64ms)
```

`video rejects` and `chronology filter` lines are the tool throwing out its own
bad hypotheses — seeing them is healthy. A jump reported as `undecided
(static) — kept` means neither the motion nor the frames could settle it (a
fade to black, a still scene); the jump survives, which is the conservative
choice: the audio proposed it for a reason.

## Tips

- **Check the result** by playing the reference with the synced track:
  ```bash
  mpv "episode.reference.mkv" --audio-file="synced.ac3"
  ```
  Listen around the segment boundaries listed in the report.
- **A low-quality reference is fine for testing.** Matching runs on 64×36
  thumbnails and 16kHz audio. But the result is tied to *that file's* timeline
  — for a different release, re-run against it (or verify the timelines are
  identical and mux the existing track across).
- **If a dub file carries several audio streams** (some do: original + dub),
  the `--dub-lang` tag decides. Use `--dub-track N` when the tags are missing
  or wrong.
- **`--speed`** is the escape hatch if automatic detection ever picks wrong.

## Batch: project.json + dubproject.py

For a whole series, put a `project.json` in the folder and let `dubproject.py`
do the rest — pair the files, sync every new pair, trim intros, and remember
what was done:

```json
{
  "reference": "The Replacements - *.mkv",
  "dub": "S02E*.mkv",
  "pairing": "probe",
  "options": { "match": "audio", "fill": false, "dub_lang": "nld" },
  "dub_default": true,
  "trim_intro": true,
  "trim_intro_min": 5.0
}
```

```bash
python3 dubproject.py "The Replacements/" --dry-run   # show the plan
python3 dubproject.py "The Replacements/"             # process everything new
```

- **`pairing: "probe"`** matches dubs to references by audio correlation
  (speed-corrected), so numbering differences between releases — the Dutch
  E11 being the English E10 — cannot mislead it. A pair is only accepted on a
  decisive score. `"episode"` pairs on `SxxEyy` in both names instead.
- **`options`** are passed straight to dubtail; `dub_default` puts the dub
  first and marks it default in the MKV.
- **`reference`/`dub`** accept a single glob or a list of globs, for folders
  where releases follow more than one naming scheme.
- **`overrides`** maps a dub filename to option overrides for that pair —
  e.g. a different commentator line-up per race:
  ```json
  "overrides": { "05x03 - GP Spanje - Race.mkv":
                 { "dub_title": "RTL5 (Olav Mol - Allard Kalff)" } }
  ```
- **`trim_intro`** cuts the reference head before the first synced segment
  (via smartcut) when it is longer than `trim_intro_min` — for series where
  the reference carries a leader the dub never had. Every trim is verified by
  correlating the finished file back against the reference; a failure stops
  the batch rather than recording a broken file as done.
- **`.dubtail.state.json`** in the folder records processed pairs, so outputs
  you have renamed are not redone, and a new drop of episodes only processes
  what is actually new. Unmatched files are listed and simply wait for their
  counterpart.

## Companion: smartcut.py

Dubtail never touches the reference video. When you do want the head removed —
say the reference carries a 64-second intro that the dub simply doesn't have —
`smartcut.py` cuts it off near-losslessly, re-encoding only the fraction of a
second between the cut point and the next seekable keyframe and stream-copying
everything else, audio and subtitles shifted along:

```bash
python3 dubtail.py "episode.dub.mkv" "episode.reference.mkv"   # sync first
python3 smartcut.py "episode.reference.nld-sync.mkv" 63.810    # then trim
```

Take the cut point from the sync run: the start of the first segment in the
report (`segments[0].ref_start`). It hides two genuinely nasty ffmpeg traps:
open-GOP I-frames that look like keyframes but cannot start a stream copy
(real join points are found by probing where the demuxer actually lands), and
input-side seeking that snaps to video keyframes and silently prepends up to
a couple of seconds of extra audio to a stream-copied track.

## Companion: reclamevrij.py

Dubtail's `--drop-ads` handles picture-in-picture breaks *while syncing a pair*.
`reclamevrij.py` is the standalone case: a single RTL GP Formula 1 recording,
no dub, no reference — just strip the ad breaks out of the one file.

RTL never cuts to a full-screen commercial. It shrinks the race into a small
window top-left and plays the ad in a yellow-framed box on the right, with
"reclame" in the corner. Black-frame and silence detectors never fire on that,
so a general commercial detector misses every break. But the yellow RTL GP
frame is a rock-solid signal: its top and bottom borders sit where the race
itself almost never puts saturated yellow. The tool scans once at 1 fps,
measures the yellow fraction in those two border bands, and marks the stretches
where the frame is present — race graphics, which are also yellow, sit outside
those bands and are ignored.

```bash
python3 reclamevrij.py "GP Australie 2011 - Race.mkv"   # -> .noads.mkv
python3 reclamevrij.py "race.mkv" --scan-only           # just list the breaks
python3 reclamevrij.py --list-profiles                  # available ad layouts
```

Each broadcaster's layout is a named `--profile` (`rtlgp` is the default and,
for now, the only one). A profile is just its accent colour and the grid zones
where its ad frame keeps that colour — adding another zender is a line of data
plus one grid measurement, no new plumbing. The same `rtlgp` profile lifts the
breaks cleanly out of every 2011 race tested, so it is not overfit to one file.

The cut is one filter pass: `trim`/`atrim` slice video and audio on the same
ranges and `concat` joins them, which re-encodes the video. A stream copy is
tempting but wrong here — open-GOP H.264 keyframes sit too far apart, so a copy
overruns each cut to the next keyframe and audio and picture drift apart by more
than a second over a race. One re-encode keeps every stream frame-locked; a fast
preset (`--preset`, `--crf`) keeps it quick, and in the dub workflow the cut
video only exists to be matched on and is then thrown away. One caveat inherent
to the format: during a break the race really is still running in the corner, so
removing the break removes that slice of race with it.

## Companion: f1dub.py

`f1dub.py` chains the whole RTL GP archive workflow into one command per race.
A race has three sources — the RTL GP broadcast (Dutch, with ad breaks), the
BBC race video (the reference), and the world-feed FX audio — and the wrapper
runs, in order: `reclamevrij.py` to strip the ads, dubtail once to align FX
onto the BBC timeline, dubtail again to place the Dutch commentary and fill its
gaps from FX, and finally your `av1_nvenc` encode — but only when the BBC
source is still H.264, since if it is already AV1 the second pass stream-copied
it and the job is done.

```bash
python3 f1dub.py 2                    # auto-find round 2's three files in --dir
python3 f1dub.py --nl a.mkv --bbc b.mkv --fx c.mkv -o out.mkv
```

Run it on the H.264 source *before* the AV1 encode: dubtail only decodes the
video to match on it, and H.264 decodes far faster than AV1, so the encode you
were doing anyway becomes the last step — now carrying the Dutch and FX tracks.
It judges each dubtail pass by its output file rather than its exit code,
because dubtail's self-verification can exhaust memory on a two-hour race, but
only after the muxed output is already written.

## Known limits

- One dub track per run. For multiple commentary feeds, run once per feed and
  mux the results together.
- Speed correction assumes a constant factor. Variable drift (bad captures,
  broken timestamps) is not modelled.
- `--match video` needs both sources to share the same camera feed. It is
  built for broadcasts, not for a re-shot or re-framed release.
- The reference timeline is authoritative: dub material with no counterpart is
  dropped, never inserted.
