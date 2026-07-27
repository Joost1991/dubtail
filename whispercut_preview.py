#!/usr/bin/env python3
"""Preview a whisper-refined reclame cut, near-lossless.

Takes the yellow-PiP anchors, refines each break's edges to the commentator's
speech boundary via the transcript (qc_breaks.propose), snaps those edges to the
nearest silence, and removes the [snapped] ranges. Audio is cut sample-exact in
one filter pass; video is cut near-lossless — only the partial GOPs at each cut
are re-encoded, the rest is stream-copied.

    python3 whispercut_preview.py "race.mkv" transcript.srt [-o out.mkv]
"""
import argparse
import atexit
import os
import re
import shutil
import subprocess
import tempfile

import qc_breaks
import reclamevrij
from smartcut import probe_streams, run


def silences(path, t0, t1):
    """Silence [start, end] intervals in [t0, t1], in ABSOLUTE time. ffmpeg's
    `-ss` re-bases silencedetect timestamps to 0, so t0 is added back — without
    that the snap treats window-relative seconds as absolute and collapses."""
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


def snap_start(path, t):
    """Move a cut start to the onset of the silence just after `t` (so the last
    spoken word is kept, the jingle after it goes)."""
    for s, e in silences(path, t - 1.0, t + 4.0):
        if e > t - 0.3:
            return max(t - 0.3, s)
    return t


def snap_end(path, t):
    """Move a cut end to the tail of the silence just before `t` (so the leader
    goes, the commentator's first word is kept)."""
    best = t
    for s, e in silences(path, t - 4.0, t + 1.0):
        if s < t + 0.3:
            best = min(t + 0.3, e)
    return best


def keyframes(path):
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-skip_frame", "nokey", "-show_entries", "frame=pts_time",
             "-of", "csv=p=0", path])
    return sorted(float(x) for x in re.findall(
        r"[\d.]+", r.stdout.decode()) if x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("srt")
    ap.add_argument("-o", "--output")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--near-lossless", action="store_true",
                    help="stream-copy interior + re-encode boundary GOPs "
                         "(fast but overshoots cuts; re-encode is the default)")
    a = ap.parse_args()

    segs = qc_breaks.parse_srt(a.srt)
    profile = reclamevrij.PROFILES[reclamevrij.DEFAULT_PROFILE]
    anchors, dur = reclamevrij.detect(a.src, profile)

    cuts = []
    for anc in anchors:
        r = qc_breaks.propose(segs, anc)
        if not r:
            continue
        cs, ce, *_ = r
        cs, ce = snap_start(a.src, cs), snap_end(a.src, ce)
        if ce - cs > 3:
            cuts.append((cs, ce))
    cuts.sort()

    print(f"\n{len(cuts)} knip(pen) (na whisper + stilte-snap):")
    tot = 0
    for cs, ce in cuts:
        tot += ce - cs
        print(f"  {qc_breaks._mmss(cs)} - {qc_breaks._mmss(ce)}   ({ce-cs:.1f}s weg)")
    print(f"  samen {tot/60:.1f} min weg van {dur/60:.1f} min\n")
    if a.plan_only:
        return

    out = a.output or os.path.splitext(a.src)[0] + ".whispercut.mkv"
    if a.near_lossless:
        carve_near_lossless(a.src, reclamevrij._keeps(cuts, dur), out)
    else:
        # low-res GPU re-encode: video+audio locked, frame-exact. The
        # near-lossless interior copy overshoots each cut to the next keyframe
        # (~68s of drift on GB), so re-encode is the reliable path for a preview.
        carve_preview(a.src, cuts, out)
    print(f"klaar: {out}")


def carve_preview(path, cuts, output, width=640):
    """Single-pass, video+audio locked, but downscaled and GPU-encoded — a QC
    preview only needs to show the action, so low res + NVENC is fast and cheap.
    trim/atrim on the same kept ranges keeps picture and sound frame-exact."""
    dur = reclamevrij._duration(path)
    keeps = reclamevrij._keeps(cuts, dur)
    n = len(keeps)
    fc = [f"[0:v:0]trim={a:.4f}:{b:.4f},setpts=PTS-STARTPTS[v{k}]"
          for k, (a, b) in enumerate(keeps)]
    fc.append("".join(f"[v{k}]" for k in range(n)) +
              f"concat=n={n}:v=1:a=0,scale={width}:-2[vout]")
    fc += [f"[0:a:0]atrim={a:.4f}:{b:.4f},asetpts=PTS-STARTPTS[a{k}]"
           for k, (a, b) in enumerate(keeps)]
    fc.append("".join(f"[a{k}]" for k in range(n)) + f"concat=n={n}:v=0:a=1[aout]")
    print(f"preview: {n} segment(en), {width}px breed, h264_nvenc (GPU)...")
    run(["ffmpeg", "-v", "error", "-stats", "-y", "-i", path,
         "-filter_complex", ";".join(fc), "-map", "[vout]", "-map", "[aout]",
         "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "30",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", output])


def carve_near_lossless(path, keeps, output):
    # temp next to the output (F:) — Python on Windows ignores TMP (uses TEMP),
    # so relying on the env would drop multi-GB scratch on the full system drive.
    tmp = tempfile.mkdtemp(prefix="whispercut-",
                           dir=os.path.dirname(os.path.abspath(output)))
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)
    streams = probe_streams(path)
    video = [s for s in streams if s["codec_type"] == "video"][0]
    codec = {"hevc": "libx265"}.get(video["codec_name"], "libx264")
    kf = keyframes(path)
    print(f"{len(kf)} keyframes; near-lossless knippen van {len(keeps)} segment(en)...")

    def kf_ge(t):
        return next((k for k in kf if k >= t - 1e-3), None)

    def kf_le(t):
        return next((k for k in reversed(kf) if k <= t + 1e-3), None)

    color = reclamevrij._color_args(video)
    enc = ["-c:v", codec, "-crf", "16", "-pix_fmt", video["pix_fmt"], *color]

    def reencode(a, b, name):
        p = os.path.join(tmp, name)
        # `-t` must be an INPUT option (before -i) so the demuxer stops reading
        # at b+; as an output option it only trims the muxed result while the
        # `select` filter keeps the decoder running to EOF (minutes per cut).
        ss = max(0.0, a - 5)
        run(["ffmpeg", "-v", "error", "-y", "-copyts", "-ss", f"{ss:.3f}",
             "-t", f"{b - ss + 0.15:.3f}", "-i", path,
             "-vf", f"select='between(t,{a:.4f},{b-0.0005:.4f})',"
             "setpts=PTS-STARTPTS", "-map", "0:v:0", "-an", "-sn", *enc,
             "-video_track_timescale", "1000", p])
        return p

    vparts = []
    for i, (a, b) in enumerate(keeps):
        k1, k2 = kf_ge(a), kf_le(b)
        parts = []
        if k1 is None or k2 is None or k1 >= k2:   # NB: k1 can be 0.0 (falsy!)
            parts.append(reencode(a, b, f"v{i}_all.mkv"))
        else:
            if k1 - a > 0.02:
                parts.append(reencode(a, k1, f"v{i}_h.mkv"))
            mid = os.path.join(tmp, f"v{i}_m.mkv")
            run(["ffmpeg", "-v", "error", "-y", "-ss", f"{k1:.3f}", "-i", path,
                 "-to", f"{k2:.3f}", "-map", "0:v:0", "-an", "-sn", "-c", "copy",
                 "-copyts", "-avoid_negative_ts", "make_zero",
                 "-video_track_timescale", "1000", mid])
            parts.append(mid)
            if b - k2 > 0.02:
                parts.append(reencode(k2, b, f"v{i}_t.mkv"))
        vparts += parts

    vlist = os.path.join(tmp, "v.txt")
    with open(vlist, "w") as f:
        for p in vparts:
            f.write(f"file '{p}'\n")
    vid = os.path.join(tmp, "video.mkv")
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i",
         vlist, "-c", "copy", vid])

    # audio: sample-exact via atrim+concat on the same keep ranges
    n = len(keeps)
    fc = ";".join(f"[0:a:0]atrim={a:.4f}:{b:.4f},asetpts=PTS-STARTPTS[a{k}]"
                  for k, (a, b) in enumerate(keeps))
    fc += ";" + "".join(f"[a{k}]" for k in range(n)) + f"concat=n={n}:v=0:a=1[o]"
    aud = os.path.join(tmp, "audio.mka")
    run(["ffmpeg", "-v", "error", "-y", "-i", path, "-filter_complex", fc,
         "-map", "[o]", "-c:a", "aac", "-b:a", "192k", aud])

    run(["ffmpeg", "-v", "error", "-y", "-i", vid, "-i", aud, "-map", "0:v:0",
         "-map", "1:a:0", "-c", "copy", output])


if __name__ == "__main__":
    main()
