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
the frame is present, and removes them near-losslessly: the file is stream-
copied, and only the sub-second stretch from each cut to the next keyframe is
re-encoded (smartcut's trick, applied per kept segment). No full re-encode — a
two-hour race is cut in a minute or two.

Usage:
  python3 reclamevrij.py "race.mkv"                 # detect + write .noads.mkv
  python3 reclamevrij.py "race.mkv" --scan-only     # just list the breaks
  python3 reclamevrij.py "race.mkv" -p rtlgp        # pick the ad layout
  python3 reclamevrij.py --list-profiles            # show the layouts
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

from smartcut import find_idr_after, probe_streams, run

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
    """Return a list of (start, end) ad intervals in seconds for `profile`."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", path,
           "-vf", f"fps={_FPS},scale={_SCAN_W}:{_SCAN_H}",
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    fsize = _SCAN_W * _SCAN_H * 3
    t, scores = 0, []
    while True:
        buf = p.stdout.read(fsize)
        if len(buf) < fsize:
            break
        a = np.frombuffer(buf, np.uint8).reshape(_SCAN_H, _SCAN_W, 3).astype(int)
        scores.append((t, profile.score(a)))
        t += 1
    p.wait()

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


def _video_segment(path, a, b, video, codec, tmp, i):
    """Video for the kept range [a, b): re-encode only [a, next-keyframe),
    stream-copy the rest. This is smartcut's trick applied to one segment."""
    idr = find_idr_after(path, a, tmp)
    parts = []
    color = []
    for flag, key in (("-color_range", "color_range"),
                      ("-colorspace", "color_space"),
                      ("-color_trc", "color_transfer"),
                      ("-color_primaries", "color_primaries")):
        if video.get(key):
            color += [flag, video[key]]
    enc = ["-c:v", codec, "-crf", "16", "-pix_fmt", video["pix_fmt"]]
    if codec == "libx264" and video.get("profile"):
        enc += ["-profile:v", video["profile"].lower().replace(" ", "")]
        if video.get("level"):
            enc += ["-level", str(video["level"] / 10)]

    end = min(idr, b)
    if end - a > 0.01:  # short re-encoded head from the cut to the keyframe
        head = os.path.join(tmp, f"v{i}_head.mkv")
        run(["ffmpeg", "-v", "error", "-y", "-copyts",
             "-ss", f"{max(0.0, a - 5):.3f}", "-i", path,
             "-vf", f"select='between(t,{a:.4f},{end - 0.0005:.4f})',"
                    f"setpts=PTS-STARTPTS",
             "-map", "0:v:0", "-an", "-sn", *enc, *color,
             "-video_track_timescale", "1000", head])
        parts.append(head)
    if b - idr > 0.01:  # bit-for-bit copy of the whole-GOP interior
        tail = os.path.join(tmp, f"v{i}_tail.mkv")
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{idr + 0.15:.3f}",
             "-i", path, "-t", f"{b - idr:.3f}", "-map", "0:v:0",
             "-an", "-sn", "-c", "copy",
             "-video_track_timescale", "1000", tail])
        parts.append(tail)

    if len(parts) == 1:
        return parts[0]
    lst = os.path.join(tmp, f"v{i}_list.txt")
    with open(lst, "w") as f:
        for p in parts:
            f.write(f"file '{p}'\n")
    joined = os.path.join(tmp, f"v{i}.mkv")
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
         "-i", lst, "-c", "copy", joined])
    return joined


def _segment(path, a, b, streams, video, codec, tmp, i):
    """One kept range as a self-contained MKV: near-lossless video plus
    stream-copied audio/subtitles, each cut with output seeking (accurate to
    ~one audio frame, and never re-timed against the video keyframes)."""
    vid = _video_segment(path, a, b, video, codec, tmp, i)
    inputs, meta, a_i, s_i = [vid], [], 0, 0
    for s in streams:
        tags = s.get("tags", {})
        if s["codec_type"] == "audio":
            part = os.path.join(tmp, f"s{i}_a{a_i}.mka")
            run(["ffmpeg", "-v", "error", "-y", "-i", path,
                 "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}",
                 "-map", f"0:a:{a_i}", "-c", "copy", part])
            for k in ("language", "title"):
                if tags.get(k):
                    meta += [f"-metadata:s:a:{a_i}", f"{k}={tags[k]}"]
            meta += [f"-disposition:a:{a_i}",
                     "default" if s.get("disposition", {}).get("default") else "0"]
            inputs.append(part)
            a_i += 1
        elif s["codec_type"] == "subtitle":
            part = os.path.join(tmp, f"s{i}_s{s_i}.mks")
            run(["ffmpeg", "-v", "error", "-y", "-i", path,
                 "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}",
                 "-map", f"0:s:{s_i}", "-c", "copy", "-f", "matroska", part])
            for k in ("language", "title"):
                if tags.get(k):
                    meta += [f"-metadata:s:s:{s_i}", f"{k}={tags[k]}"]
            inputs.append(part)
            s_i += 1
    seg = os.path.join(tmp, f"seg{i}.mkv")
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for p in inputs:
        cmd += ["-i", p]
    cmd += ["-map", "0:v:0"]
    for j in range(1, len(inputs)):
        cmd += ["-map", f"{j}:0"]
    run(cmd + ["-c", "copy", *meta, seg])
    return seg


def carve(path, ivals, output, crf=None):
    """Remove the reclame intervals near-losslessly: each kept race segment is
    cut smartcut-style (only the sub-second head up to the next keyframe is
    re-encoded), then all segments are concatenated with a pure stream copy."""
    dur = _duration(path)
    keeps = _keeps(ivals, dur)
    streams = probe_streams(path)
    video = [s for s in streams if s["codec_type"] == "video"
             and s.get("codec_name") not in ("mjpeg", "png")][0]
    codec = {"h264": "libx264", "hevc": "libx265"}.get(video["codec_name"])
    if not codec:
        sys.exit(f"unsupported video codec: {video['codec_name']}")

    tmp = tempfile.mkdtemp(prefix="reclamevrij-")
    segs = []
    for i, (a, b) in enumerate(keeps):
        print(f"  segment {i + 1}/{len(keeps)}: {_mmss(a)}-{_mmss(b)} "
              f"({b - a:.0f}s)")
        segs.append(_segment(path, a, b, streams, video, codec, tmp, i))

    lst = os.path.join(tmp, "concat.txt")
    with open(lst, "w") as f:
        for s in segs:
            f.write(f"file '{s}'\n")
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
         "-i", lst, "-c", "copy", "-map_metadata", "0", output])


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
    a = ap.parse_args()

    if a.list_profiles:
        for name in sorted(PROFILES):
            print(f"  {name:10s} {PROFILES[name].desc}")
        return
    if not a.input:
        ap.error("the input file is required")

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
    print(f"\nnear-lossless knippen (alleen keyframe-randen encoden) -> {out}")
    carve(a.input, ivals, out)
    print(f"klaar: {out}  (~{(dur - total)/60:.1f} min reclamevrij)")


if __name__ == "__main__":
    main()
