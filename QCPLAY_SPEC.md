# Spec: `qcplay` — side-by-side sync-QC player for dubtail

A small standalone application to **visually verify a dubtail cut/sync** by
playing two video streams side by side, aligned, with smooth real-time
playback. Build it in whatever language you like (Python+PyAV, Rust+ffmpeg,
C+SDL, …) as long as it is self-contained and the playback is smooth.

## 1. Background (what this is for)

This is part of an F1-2011 dubbing pipeline. Per race, a tool called **dubtail**
takes a Dutch commentary broadcast (RTL, with its ad breaks cut out — call it
the **NL feed**) and aligns it onto a clean **BBC** race video (the reference).
Because the NL feed has ads removed, it is shorter and lands in the BBC timeline
as a series of **segments, each at its own time offset**.

We want to eyeball that this alignment is correct: play the **BBC reference**
and the **NL feed** next to each other, aligned per dubtail's offsets, and jump
to each cut to confirm the on-screen action tracks the reference frame-for-frame.

Why not an NLE (DaVinci Resolve): stacking the two streams there forces a
background composite/render that makes scrubbing laggy. This tool composites
nothing — it just decodes two frames and draws them side by side — so there is
nothing to render and playback stays smooth.

## 2. Inputs

Everything is discovered from a round number `N` in a media folder (default
`F:\f1`). Three inputs matter (audio is optional, see §6):

| Role | File pattern (glob by round number) | Format |
|---|---|---|
| **BBC reference video** | `Formula1.2011.Round{NN}.*x264*Chapter*.mkv` (excl. `NL+FX`) | h264, **50 fps**, 1920×1080 |
| **NL feed video** | `{NN}x02 - GP * - Race.noads.mkv` | h264, **25 fps**, 1920×1080 |
| **dubtail report** | `Formula1.2011.Round{NN}.*Chapter_02.NL+FX.report.json` | JSON, see §3 |

`{NN}` is the zero-padded round, e.g. `09`. Note the NL filename has spaces.
(A reference Python discovery helper `f1dub.discover(round, dir)` already exists
in the repo and returns `(nl, bbc, fx, noads)`; you can replicate its globbing.)

Both videos are the same 1920×1080 but **different frame rates** (50 vs 25) —
always map by **time in seconds**, never by frame index.

## 3. The dubtail report (the alignment data)

JSON. The only fields you need:

```json
{
  "atempo_applied": null,          // speed factor or null; see nl_a below
  "segments": [
    {"ref_start": 1.28,  "ref_end": 64.28,   "offset": 1.22},
    {"ref_start": 71.08, "ref_end": 941.85,  "offset": 7.86},
    {"ref_start": 941.9, "ref_end": 963.8,   "offset": 7.9},
    ...                               // ~10-15 segments, offset grows over time
  ],
  "ref_silent": [[0.0, 1.28], [64.28, 71.08], ...]   // gaps: BBC has no NL
}
```

- `segments`: sorted, non-overlapping ranges **on the BBC/reference timeline**
  (seconds). Each carries the `offset` that maps BBC time to NL-feed time.
- `ref_silent`: the complementary gaps (intro, removed ad breaks, outro) where
  the NL feed contributes nothing.

### The core mapping

Let `nl_a = atempo_applied or 1.0` (a speed factor; almost always `1.0`).

For a BBC-timeline time **t** (seconds):

1. Find the segment with `ref_start ≤ t < ref_end`.
2. If found → **NL feed time = (t − offset) × nl_a**. Show that NL frame.
3. If not found (t is in a gap) → the NL side shows **black** (no counterpart).

So as the BBC plays linearly, the NL side advances in lockstep **within** a
segment (constant offset) and **jumps** at each segment boundary (offset
changes). Those jumps are exactly the cuts you are inspecting — they are correct,
not glitches.

## 4. What the app must do

1. **Side by side**: BBC left, NL right, equal size, one window. (A PiP/overlay
   toggle is a nice-to-have, not required.)
2. **Smooth real-time playback**, driven by the BBC as the master clock. Play /
   pause (space), seek, frame-step (←/→). Internally you may **downscale** each
   side (e.g. to ~480–540p) to guarantee smoothness — QC only needs to see the
   action, not full res.
3. **Jump to cuts**: hotkeys for previous/next segment boundary (e.g. `[` / `]`).
   Landing exactly on each cut and watching the transition is the main QC action.
4. **On-screen readout**: current time, current segment (`seg 4/11`), that
   segment's `offset` (`+142.25s`), and a clear indicator when in a gap (no NL).
5. **Launch per round**: `qcplay 9` (auto-discover round 9) or explicit paths.

## 5. Suggested implementation (open to change)

- **Two decoders** (e.g. PyAV / libav), one per file, decoding **forward** for
  smoothness (do **not** re-seek per frame).
- Master clock advances BBC time by `1/bbc_fps` per tick. Each tick: pull/emit
  the BBC frame at `t`; compute NL time; emit the NL frame at that NL time.
- Within a segment both decoders run forward. **At a segment boundary**, seek the
  NL decoder once to the new NL-in point (`ref_start − offset`) — seek to the
  keyframe before it, then decode forward to the exact time (frame-accurate).
- **Downscale on decode** (libav `reformat`/`scale`) for CPU headroom; two 1080p
  streams at full res in a hand-rolled loop will not stay smooth.
- Display + input: pygame / SDL2 / PySide — whatever is simplest in your language.

## 6. Audio (optional)

Nice-to-have: play the **NL dub audio** aligned (from the same `.noads.mkv`), so
you also hear the commentary land on the action. Same per-segment mapping. If it
complicates smooth video, ship video-only first; audio can follow.

## 7. Gotchas

- **fps mismatch** (50 vs 25): map by seconds. The NL side simply holds each
  frame ~2× relative to BBC — expected.
- **Frame-accurate NL seeks** at boundaries: keyframe-before + decode-forward.
- **Gaps**: render black on the NL side for any `t` not covered by a segment.
- **Segment lookup**: precompute; during playback just detect boundary crossings
  to trigger the single NL re-seek.
- All media is `.mkv` h264 — trivially decodable by ffmpeg/libav (this is *why*
  a Resolve-free tool is easier: ffmpeg reads it directly).

## 8. Definition of done

`qcplay 9` opens a window: BBC and NL side by side, playing smoothly and in sync;
`[`/`]` snap to each cut; the readout shows the segment/offset; gaps show black on
the NL side. Correct dubs track frame-for-frame; a mis-placed cut is obvious.
