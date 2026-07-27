#!/usr/bin/env python3
"""Reclamevrij — strip picture-in-picture ad breaks from a broadcast recording.

Some broadcasters do not cut to a full-screen commercial. RTL's Formula 1 feed
shrinks the race into a small window top-left and plays the ad in a yellow-
framed box on the right, with "reclame" in the corner. Black-frame / silence
detectors never fire on this, but the yellow frame is a rock-solid signal: its
top and bottom borders sit in fixed screen positions where the race itself
almost never puts saturated yellow.

Each broadcaster's layout is a `Profile` (see PROFILES): the accent colour and
the grid zones where its ad frame keeps that colour. The tool scans once at
1 fps measuring the colour fraction in those zones, marks the stretches where
the frame is present, and removes them by cutting every stream on the same
ranges in one filter pass (`trim`/`atrim` + `concat`). That re-encodes the
video, which sounds wasteful, but a frame-exact interior cut cannot be done by
stream copy: open-GOP H.264 keyframes sit too far apart and a copy overruns the
cut to the next one, drifting audio and picture apart by over a second across a
race. One re-encode keeps them locked. In the dub workflow the cut video is
only matched on and then discarded, so a fast preset here costs nothing.

Usage:
  python3 reclamevrij.py "race.mkv"                 # detect + write .noads.mkv
  python3 reclamevrij.py "race.mkv" --scan-only     # just list the breaks
  python3 reclamevrij.py "race.mkv" -p rtlgp        # pick the ad layout
  python3 reclamevrij.py --list-profiles            # show the layouts
"""
import argparse
import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from smartcut import probe_streams, run

# --- scan resolution (shared by every profile) ------------------------------
_SCAN_W, _SCAN_H = 320, 180   # analysis resolution (6x6 grid = 53x30 px cells)
_FPS = 1                      # one sample per second is plenty for ~2min breaks


def _sat_color(rmin, gmin, bmax, rb, gb):
    """Build a saturated-hue mask test: R/G high, B low, and a colour gap so a
    grey/white highlight does not pass. Parameters isolate one broadcast's
    accent colour (RTL's ~#F2C200 yellow, another zender's blue, ...)."""
    def test(a):
        R, G, B = a[..., 0], a[..., 1], a[..., 2]
        return (R > rmin) & (G > gmin) & (B < bmax) & \
               ((R - B) > rb) & ((G - B) > gb)
    return test


class Profile:
    """One broadcaster's picture-in-picture ad layout.

    The frame is split into a 6x6 grid. `zones` names the (row0,row1,col0,col1)
    grid cells where this broadcaster's ad frame keeps its accent colour and the
    race almost never does; the score is the mean colour fraction over them.
    `thr` is the presence threshold; the rest shapes the raw hits into breaks.
    """

    def __init__(self, name, desc, color, zones, thr,
                 min_len=15.0, merge_gap=12.0, pad=0.7):
        self.name, self.desc = name, desc
        self.color, self.zones, self.thr = color, zones, thr
        self.min_len, self.merge_gap, self.pad = min_len, merge_gap, pad

    def score(self, a):
        m = self.color(a)
        gh, gw = _SCAN_H // 6, _SCAN_W // 6
        vals = [m[r0 * gh:r1 * gh, c0 * gw:c1 * gw].mean()
                for r0, r1, c0, c1 in self.zones]
        return sum(vals) / len(vals)


PROFILES = {
    # RTL GP Formula 1: race shrinks top-left, commercial in a yellow-framed
    # box on the right, "reclame" in the corner. The yellow frame's top band
    # (rows 0-1) and bottom band (row 5), right two-thirds (cols 2-5), score
    # ~0.5-0.7 during an ad and ~0.01 on race footage.
    "rtlgp": Profile(
        "rtlgp", "RTL GP Formula 1 - yellow PiP frame, 'reclame' corner",
        _sat_color(150, 110, 95, 90, 55),
        zones=[(0, 2, 2, 6), (5, 6, 2, 6)], thr=0.20),
}
DEFAULT_PROFILE = "rtlgp"


def detect(path, profile):
    """Return a list of (start, end) ad intervals in seconds for `profile`.

    Raises RuntimeError when the decode dies or stops early (I/O hiccup,
    killed ffmpeg): a truncated scan silently misses every later break, so
    it must never be mistaken for — let alone cached as — a complete one."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", path,
           "-vf", f"fps={_FPS},scale={_SCAN_W}:{_SCAN_H}",
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    err = tempfile.TemporaryFile()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
    fsize = _SCAN_W * _SCAN_H * 3
    t, scores = 0, []
    while True:
        buf = p.stdout.read(fsize)
        if len(buf) < fsize:
            break
        a = np.frombuffer(buf, np.uint8).reshape(_SCAN_H, _SCAN_W, 3).astype(int)
        scores.append((t, profile.score(a)))
        t += 1
    rc = p.wait()
    file_dur = _duration(path)
    if rc != 0 or t < 0.95 * file_dur:
        err.seek(0)
        tail = err.read()[-500:].decode("utf-8", "replace").strip()
        raise RuntimeError(
            f"reclame-scan stopte vroeg: {t}s van {file_dur:.0f}s gedecodeerd "
            f"(ffmpeg exit {rc})" + (f"\n{tail}" if tail else ""))
    err.close()

    on = [t for t, s in scores if s > profile.thr]
    # group consecutive-ish "on" seconds into intervals
    ivals = []
    for t in on:
        if ivals and t - ivals[-1][1] <= profile.merge_gap:
            ivals[-1][1] = t
        else:
            ivals.append([t, t])
    # widen for the wipe, drop blips, clamp to file bounds
    dur = scores[-1][0] + 1 if scores else 0
    out = []
    for a, b in ivals:
        if b - a + 1 < profile.min_len:
            continue
        out.append((max(0.0, a - profile.pad), min(dur, b + 1 + profile.pad)))
    return out, dur


def _silences(path, t0, t1):
    """Silence [start, end] intervals within [t0, t1], in ABSOLUTE time. ffmpeg's
    `-ss` re-bases silencedetect to 0, so t0 is added back."""
    import re
    r = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{t0:.3f}", "-to",
         f"{t1:.3f}", "-i", path, "-af", "silencedetect=noise=-32dB:d=0.20",
         "-f", "null", "-"], capture_output=True, text=True)
    outs, cur = [], None
    for m in re.finditer(r"silence_(start|end): ([\d.]+)", r.stderr):
        if m.group(1) == "start":
            cur = float(m.group(2)) + t0
        elif cur is not None:
            outs.append((cur, float(m.group(2)) + t0))
            cur = None
    return outs


def _snap_start(path, t):
    """Move a cut start onto the silence just after `t` — his last word is kept,
    the jingle after it goes."""
    for s, e in _silences(path, t - 1.0, t + 4.0):
        if e > t - 0.3:
            return max(t - 0.3, s)
    return t


def _snap_end(path, t):
    """Move a cut end onto the silence just before `t` — the leader goes, his
    first word back is kept."""
    best = t
    for s, e in _silences(path, t - 4.0, t + 1.0):
        if s < t + 0.3:
            best = min(t + 0.3, e)
    return best


def whisper_breaks(path, srt, profile):
    """Refine the yellow-PiP anchors to the commentator's speech edges using a
    whisper transcript (qc_breaks.propose): keep his wind-down as the break
    opens and his return (however worded) as it ends, drop the jingle + ads in
    between, then snap each edge to the nearest silence. Returns the ad intervals
    to remove — a drop-in for detect()'s output."""
    import qc_breaks   # lazy: qc_breaks imports us, so avoid a load-time cycle
    anchors, dur = detect(path, profile)
    segs = qc_breaks.parse_srt(srt)
    out = []
    for anc in anchors:
        r = qc_breaks.propose(segs, anc)
        if not r:
            out.append(anc)          # no transcript help here — keep the raw PiP
            continue
        cs, ce = _snap_start(path, r[0]), _snap_end(path, r[1])
        if ce - cs > 3:
            out.append((cs, ce))
    return out, dur


def _mmss(s):
    return f"{int(s) // 60:02d}:{int(s) % 60:02d}"


def _duration(path):
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path])
    return float(r.stdout.decode().strip())


def _keeps(ivals, dur):
    """Complement of the reclame intervals within [0, dur] — the race to keep."""
    keeps, cursor = [], 0.0
    for a, b in ivals:
        if a - cursor > 0.5:
            keeps.append((cursor, a))
        cursor = max(cursor, b)
    if dur - cursor > 0.5:
        keeps.append((cursor, dur))
    return keeps


def _joins(ivals, dur):
    """Where each removed block leaves a seam in the *cut* file: the running
    length of the kept material before it.

    dubtail has to place its segment edges exactly on these, and it cannot find
    them by matching (picture motion puts them up to 1.5s off, which plays the
    first syllable of the commentator's return into the ad gap). Whoever made
    the cut knows them exactly, so they are written out next to the file.
    """
    joins, acc = [], 0.0
    for a, b in _keeps(ivals, dur)[:-1]:
        acc += b - a
        joins.append(round(acc, 3))
    return joins


def write_joins(path, ivals, dur, source):
    data = {"source": os.path.basename(source), "duration": round(dur, 3),
            "ad_breaks": [[round(a, 3), round(b, 3)] for a, b in ivals],
            "joins": _joins(ivals, dur)}
    with open(path, "w") as f:
        json.dump(data, f, indent=1)
    return data["joins"]


def _color_args(video):
    color = []
    for flag, key in (("-color_range", "color_range"),
                      ("-colorspace", "color_space"),
                      ("-color_trc", "color_transfer"),
                      ("-color_primaries", "color_primaries")):
        if video.get(key):
            color += [flag, video[key]]
    return color


def _cut_subs(path, keeps, idx, tmp):
    """Cut one subtitle stream to the kept ranges. Timed text carries exact
    timestamps, so a per-range copy joined with the concat demuxer does not
    drift the way stream-copied audio does."""
    parts = []
    for k, (a, b) in enumerate(keeps):
        part = os.path.join(tmp, f"sub{idx}_{k}.mks")
        run(["ffmpeg", "-v", "error", "-y", "-i", path, "-ss", f"{a:.3f}",
             "-t", f"{b - a:.3f}", "-map", f"0:s:{idx}", "-c", "copy",
             "-f", "matroska", part])
        parts.append(part)
    lst = os.path.join(tmp, f"sub{idx}_list.txt")
    with open(lst, "w") as f:
        for p in parts:
            f.write(f"file '{p}'\n")
    out = os.path.join(tmp, f"subs{idx}.mks")
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
         "-i", lst, "-c", "copy", "-f", "matroska", out])
    return out


def carve(path, ivals, output, crf=20, preset="veryfast", scale=None):
    """Remove the reclame intervals, cutting every stream A/V-locked.

    A frame-exact *interior* cut cannot be done reliably by stream copy: with
    open-GOP H.264 the seekable keyframes sit far apart, so a copy ending inside
    a GOP overruns the cut point to the next keyframe — and that overrun is what
    drifts audio and picture apart (up to a second and a half by the end of a
    race). So the cut is one filter pass instead: `trim`/`atrim` slice video and
    every audio track on the same [start, end) ranges and `concat` joins them,
    which re-encodes the video. In the dub workflow that video only ever exists
    to be matched on and is then discarded (the finished file carries the
    reference's picture), so a fast, good-enough re-encode here costs nothing.
    Subtitles keep their exact timestamps and are cut per range and muxed in.
    """
    dur = _duration(path)
    keeps = _keeps(ivals, dur)
    streams = probe_streams(path)
    video = [s for s in streams if s["codec_type"] == "video"
             and s.get("codec_name") not in ("mjpeg", "png")][0]
    codec = {"hevc": "libx265"}.get(video["codec_name"], "libx264")
    audios = [s for s in streams if s["codec_type"] == "audio"]
    subs = [s for s in streams if s["codec_type"] == "subtitle"]

    for i, (a, b) in enumerate(keeps):
        print(f"  segment {i + 1}/{len(keeps)}: {_mmss(a)}-{_mmss(b)} "
              f"({b - a:.0f}s)")

    n = len(keeps)
    fc = [f"[0:v:0]trim={a:.4f}:{b:.4f},setpts=PTS-STARTPTS[v{k}]"
          for k, (a, b) in enumerate(keeps)]
    # In the dub workflow the cut video is only matched on and then discarded, so
    # `scale` can shrink it (e.g. 640) to make this re-encode fast and small —
    # dubtail down-scales for motion matching anyway. Audio stays untouched.
    vcat = "".join(f"[v{k}]" for k in range(n))
    if scale:
        fc.append(f"{vcat}concat=n={n}:v=1:a=0,scale={scale}:-2[vout]")
    else:
        fc.append(f"{vcat}concat=n={n}:v=1:a=0[vout]")
    maps, meta = ["-map", "[vout]"], []
    for ai in range(len(audios)):
        fc += [f"[0:a:{ai}]atrim={a:.4f}:{b:.4f},asetpts=PTS-STARTPTS[a{ai}_{k}]"
               for k, (a, b) in enumerate(keeps)]
        fc.append("".join(f"[a{ai}_{k}]" for k in range(n)) +
                  f"concat=n={n}:v=0:a=1[aout{ai}]")
        maps += ["-map", f"[aout{ai}]"]
        tags = audios[ai].get("tags", {})
        for key in ("language", "title"):
            if tags.get(key):
                meta += [f"-metadata:s:a:{ai}", f"{key}={tags[key]}"]
        meta += [f"-disposition:a:{ai}", "default"
                 if audios[ai].get("disposition", {}).get("default") else "0"]

    tmp = tempfile.mkdtemp(prefix="reclamevrij-")
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)  # never leak temp
    av = os.path.join(tmp, "av.mkv") if subs else output
    print(f"  cutting {n} segment(s) A/V-locked (x264 crf {crf}, {preset})...")
    run(["ffmpeg", "-v", "error", "-y", "-i", path,
         "-filter_complex", ";".join(fc), *maps,
         "-c:v", codec, "-crf", str(crf), "-preset", preset,
         "-pix_fmt", video["pix_fmt"], *_color_args(video),
         "-c:a", "aac", "-b:a", "192k", *meta, av])

    if subs:
        cmd, smeta = ["ffmpeg", "-v", "error", "-y", "-i", av], []
        for si in range(len(subs)):
            cmd += ["-i", _cut_subs(path, keeps, si, tmp)]
            tags = subs[si].get("tags", {})
            for key in ("language", "title"):
                if tags.get(key):
                    smeta += [f"-metadata:s:s:{si}", f"{key}={tags[key]}"]
        cmd += ["-map", "0"]
        for si in range(len(subs)):
            cmd += ["-map", f"{si + 1}:0"]
        run(cmd + ["-c", "copy", *smeta, output])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?", help="broadcast recording MKV")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("-p", "--profile", default=DEFAULT_PROFILE,
                    choices=sorted(PROFILES),
                    help=f"ad layout to detect (default {DEFAULT_PROFILE})")
    ap.add_argument("--list-profiles", action="store_true",
                    help="list the available profiles and exit")
    ap.add_argument("--scan-only", action="store_true",
                    help="detect and print breaks, do not write a file")
    ap.add_argument("--breaks-from", metavar="JSON",
                    help="skip detection: cut the ad ranges listed in this "
                         "JSON (as written/edited by qcplay --ads)")
    ap.add_argument("--whisper", metavar="SRT",
                    help="refine each yellow-PiP break to the commentator's "
                         "speech edges using this faster-whisper transcript "
                         "(keeps his wind-down + return, drops jingle/ads)")
    ap.add_argument("--crf", type=int, default=20,
                    help="video quality of the re-encode (lower=better, def 20)")
    ap.add_argument("--preset", default="veryfast",
                    help="x264/x265 speed preset (default veryfast)")
    ap.add_argument("--scale", type=int, metavar="W",
                    help="downscale the cut video to this width (audio kept "
                         "full). For a match-only dub noads there is no reason "
                         "to keep 1080p — e.g. --scale 640 is far faster/smaller")
    a = ap.parse_args()

    if a.list_profiles:
        for name in sorted(PROFILES):
            print(f"  {name:10s} {PROFILES[name].desc}")
        return
    if not a.input:
        ap.error("the input file is required")

    if a.breaks_from:
        data = json.load(open(a.breaks_from))
        ivals = [tuple(map(float, iv)) for iv in data["ad_breaks"]]
        dur = _duration(a.input)
        print(f"reclame-blokken uit {os.path.basename(a.breaks_from)}")
    elif a.whisper:
        profile = PROFILES[a.profile]
        print(f"scanning for ad breaks (profile: {profile.name}) + "
              f"whisper-verfijning van de randen...")
        ivals, dur = whisper_breaks(a.input, a.whisper, profile)
    else:
        profile = PROFILES[a.profile]
        print(f"scanning for ad breaks (profile: {profile.name})...")
        ivals, dur = detect(a.input, profile)
    if not ivals:
        print("no ad breaks found")
        return
    total = sum(b - a for a, b in ivals)
    print(f"\n{len(ivals)} reclame-blokken, samen {total/60:.1f} min "
          f"(van {dur/60:.1f} min):")
    for x, y in ivals:
        print(f"  {_mmss(x)} - {_mmss(y)}   ({int(y - x)}s)")
    if a.scan_only:
        return

    out = a.output or os.path.splitext(a.input)[0] + ".noads.mkv"
    print(f"\nA/V-locked knippen -> {out}"
          + (f"  (video -> {a.scale}px)" if a.scale else ""))
    carve(a.input, ivals, out, a.crf, a.preset, a.scale)
    # always, not on request: dubtail needs these to place its segment edges,
    # and an option would eventually be forgotten on some race
    sidecar = os.path.splitext(out)[0] + ".joins.json"
    write_joins(sidecar, ivals, dur, a.input)
    print(f"  naden -> {os.path.basename(sidecar)}")
    print(f"klaar: {out}  (~{(dur - total)/60:.1f} min reclamevrij)")


if __name__ == "__main__":
    main()
