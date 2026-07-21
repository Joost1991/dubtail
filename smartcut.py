#!/usr/bin/env python3
"""Smartcut — remove the head of an MKV up to a cut point, near-losslessly.

Companion to Dubtail for the case where the reference carries an intro the
dub does not have (Dubtail leaves the reference intact by design; this tool
does the cutting). Only the short stretch from the cut point to the next
seekable keyframe is re-encoded; everything after is copied bit-for-bit.

The fiddly parts this encapsulates, learned the hard way:
  - Not every I-frame is a valid join point: open-GOP I-frames look like
    keyframes in ffprobe but a stream-copy cannot start on them. The real
    IDR points are discovered by probing where the demuxer actually lands.
  - Seeking with -ss BEFORE the input on a file that has video snaps to
    video keyframes; a stream-copied audio track then silently gains the
    audio between the keyframe and the cut point (1.5s of desync in our
    first attempt). Audio is therefore cut with OUTPUT seeking, which drops
    packets before the cut point (accurate to one audio frame, ~32ms).

Usage:
  python3 smartcut.py <input.mkv> <cut_seconds> [-o output.mkv]
"""
import argparse
import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, **kw)


def probe_streams(path):
    r = run(["ffprobe", "-v", "error", "-show_entries",
             "stream=index,codec_type,codec_name,profile,level,pix_fmt,"
             "color_range,color_space,color_transfer,color_primaries"
             ":stream_tags=language,title:stream_disposition=default",
             "-of", "json", path])
    return json.loads(r.stdout)["streams"]


def find_idr_after(path, t, tmp):
    """First seekable keyframe (IDR) at or after t, found empirically:
    probe where the demuxer lands for increasing seek targets. A 1-frame
    stream copy with -copyts reveals the true landing pts."""
    probe = os.path.join(tmp, "probe.mkv")
    for delta in (0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
        run(["ffmpeg", "-v", "error", "-y", "-copyts", "-ss", f"{t + delta:.3f}",
             "-i", path, "-map", "0:v:0", "-c", "copy", "-frames:v", "1", probe])
        r = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "frame=pts_time", "-of", "csv=p=0", probe])
        pts = float(r.stdout.decode().strip().strip(","))
        if pts >= t - 1e-3:
            return pts
    sys.exit(f"no seekable keyframe found within 32s after {t:.3f}s")


def smart_cut(input_path, cut, output, crf=16):
    """Programmatic entry point; see the module docstring for what it does."""
    class args:  # keep the body below unchanged
        pass
    args.input, args.cut, args.crf = input_path, cut, crf
    out = output
    tmp = tempfile.mkdtemp(prefix="smartcut-")
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)  # never leak temp

    streams = probe_streams(args.input)
    video = [s for s in streams if s["codec_type"] == "video"
             and s.get("codec_name") not in ("mjpeg", "png")][0]
    codec = {"h264": "libx264", "hevc": "libx265"}.get(video["codec_name"])
    if not codec:
        sys.exit(f"unsupported video codec: {video['codec_name']}")

    idr = find_idr_after(args.input, args.cut, tmp)
    print(f"cut {args.cut:.3f}s; next seekable keyframe {idr:.3f}s "
          f"-> re-encoding {idr - args.cut:.2f}s, copying the rest")

    # head: decode from before the cut, keep exactly [cut, idr), match params
    head = os.path.join(tmp, "head.mkv")
    color = []
    for flag, key in (("-color_range", "color_range"),
                      ("-colorspace", "color_space"),
                      ("-color_trc", "color_transfer"),
                      ("-color_primaries", "color_primaries")):
        if video.get(key):
            color += [flag, video[key]]
    enc = ["-c:v", codec, "-crf", str(args.crf), "-pix_fmt", video["pix_fmt"]]
    if codec == "libx264" and video.get("profile"):
        enc += ["-profile:v", video["profile"].lower().replace(" ", "")]
        if video.get("level"):
            enc += ["-level", str(video["level"] / 10)]
    run(["ffmpeg", "-v", "error", "-y", "-copyts",
         "-ss", f"{max(0.0, args.cut - 5):.3f}", "-i", args.input,
         "-vf", f"select='between(t,{args.cut:.4f},{idr - 0.0005:.4f})',"
                f"setpts=PTS-STARTPTS",
         "-map", "0:v:0", "-an", "-sn", *enc, *color,
         "-video_track_timescale", "1000", head])

    # tail: pure stream copy from the IDR (seek just past it, snaps back)
    tail = os.path.join(tmp, "tail.mkv")
    run(["ffmpeg", "-v", "error", "-y", "-ss", f"{idr + 0.15:.3f}",
         "-i", args.input, "-map", "0:v:0", "-an", "-sn", "-c", "copy",
         "-video_track_timescale", "1000", tail])
    lst = os.path.join(tmp, "list.txt")
    with open(lst, "w") as f:
        f.write(f"file '{head}'\nfile '{tail}'\n")
    joined = os.path.join(tmp, "video.mkv")
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
         "-i", lst, "-c", "copy", joined])

    # audio and subtitles: cut each track to its own file first, with -ss as
    # an OUTPUT option (drops packets before the cut point, accurate to one
    # audio frame). Cutting per track avoids two traps at once: input-side
    # seeking snapping to video keyframes, and an output-side -ss on the
    # final mux trimming the already-cut video again.
    inputs, meta, a_i, s_i = [joined], [], 0, 0
    for s in streams:
        tags = s.get("tags", {})
        if s["codec_type"] == "audio":
            part = os.path.join(tmp, f"a{a_i}.mka")
            run(["ffmpeg", "-v", "error", "-y", "-i", args.input,
                 "-ss", f"{args.cut:.3f}", "-map", f"0:a:{a_i}",
                 "-c", "copy", part])
            for k in ("language", "title"):
                if tags.get(k):
                    meta += [f"-metadata:s:a:{a_i}", f"{k}={tags[k]}"]
            meta += [f"-disposition:a:{a_i}",
                     "default" if s.get("disposition", {}).get("default") else "0"]
            inputs.append(part)
            a_i += 1
        elif s["codec_type"] == "subtitle":
            part = os.path.join(tmp, f"s{s_i}.mks")
            run(["ffmpeg", "-v", "error", "-y", "-i", args.input,
                 "-ss", f"{args.cut:.3f}", "-map", f"0:s:{s_i}",
                 "-c", "copy", "-f", "matroska", part])
            for k in ("language", "title"):
                if tags.get(k):
                    meta += [f"-metadata:s:s:{s_i}", f"{k}={tags[k]}"]
            inputs.append(part)
            s_i += 1
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for p in inputs:
        cmd += ["-i", p]
    cmd += ["-map", "0:v:0"]
    for i in range(1, len(inputs)):
        cmd += ["-map", f"{i}:0"]
    run(cmd + ["-c", "copy", *meta, out])

    starts = []
    for sel in ["v:0"] + [f"a:{i}" for i in range(a_i)]:
        r = run(["ffprobe", "-v", "error", "-select_streams", sel,
                 "-show_entries", "packet=pts_time", "-of", "csv=p=0", out])
        starts.append(f"{sel}={r.stdout.decode().splitlines()[0].strip(',')}")
    print("stream starts: " + "  ".join(starts))
    print(f"done: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", help="source MKV (e.g. a Dubtail output)")
    ap.add_argument("cut", type=float, help="cut point in seconds; "
                    "everything before it is removed")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--crf", type=int, default=16,
                    help="quality of the short re-encoded head (default 16)")
    a = ap.parse_args()
    smart_cut(a.input, a.cut,
              a.output or os.path.splitext(a.input)[0] + ".trimmed.mkv", a.crf)


if __name__ == "__main__":
    main()
