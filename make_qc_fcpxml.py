#!/usr/bin/env python3
"""Build a DaVinci Resolve FCPXML to eyeball a dubtail cut/sync, per race.

Timeline (from a dubtail --report):
  V1  the reference (BBC) video, full length on the primary storyline
  A1  the FX audio, aligned, full length
  V2  the NL dub video as a picture-in-picture, one clip per matched segment,
      each placed at its reference-timeline offset
  A2  the NL dub audio, same clips (video+audio are one linked asset-clip, so
      nudging a segment in Resolve keeps picture and sound together)

Everything the NL feed contributes is a slice of the (reclame-cut) noads placed
where dubtail decided it belongs, so scrubbing the timeline shows whether each
cut landed right: the PiP action must track the reference frame for frame.

Usage:
  python3 make_qc_fcpxml.py 9              # auto: discover round 9, build QC
  python3 make_qc_fcpxml.py 9 --dir F:/f1
"""
import argparse
import json
import os
import subprocess
import sys
from urllib.parse import quote

import f1dub    # reuse its per-round discovery

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = "F:/f1/_tmp"        # keep scratch off the chronically-full system drive


def sh(cmd, **kw):
    env = {**os.environ, "TMP": TMP, "TEMP": TMP}
    return subprocess.run(cmd, env=env, **kw)


def dur_s(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    return float(r.stdout.strip())


def fileurl(path):
    return "file:///" + quote(path.replace("\\", "/"), safe="/:")


def rt(seconds, fps):
    """A frame-aligned FCPXML rational time string, e.g. '3554/50s'."""
    return f"{round(seconds * fps)}/{fps}s"


def video_fps(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=r_frame_rate", "-of",
                        "csv=p=0", path], capture_output=True, text=True)
    n, d = r.stdout.strip().split("/")
    return round(int(n) / int(d))


def build(report_path, bbc, fx, nl, out_path, project,
          tl_fps, nl_fps, pip_scale=0.42, pip_pos=(45, 22)):
    # NB: Resolve reads FCPXML transform position as "100 = frame height", i.e.
    # 1 unit = 1080/100 = 10.8 px. So (45, 22) -> ~(486, 238) px = bottom-right.
    rep = json.load(open(report_path))
    nl_a = rep.get("atempo_applied") or 1.0     # dub-file time = analysis * nl_a
    segs = rep["segments"]

    bbc_d, fx_d, nl_d = dur_s(bbc), dur_s(fx), dur_s(nl)
    tl_dur = max(bbc_d, max(s["ref_end"] for s in segs))

    L = []
    w = L.append
    w('<?xml version="1.0" encoding="UTF-8"?>')
    w('<!DOCTYPE fcpxml>')
    w('<fcpxml version="1.9">')
    w('  <resources>')
    w(f'    <format id="r1" name="FFVideoFormatRateV1" frameDuration="1/{tl_fps}s" '
      f'width="1920" height="1080"/>')
    w(f'    <format id="r2" name="FFVideoFormatRateV2" frameDuration="1/{nl_fps}s" '
      f'width="1920" height="1080"/>')
    w(f'    <asset id="bbc" name="BBC feed" start="0s" hasVideo="1" '
      f'format="r1" duration="{rt(bbc_d, tl_fps)}">')
    w(f'      <media-rep kind="original-media" src="{fileurl(bbc)}"/>')
    w('    </asset>')
    w(f'    <asset id="fx" name="FX" start="0s" hasAudio="1" audioSources="1" '
      f'audioChannels="2" duration="{rt(fx_d, tl_fps)}">')
    w(f'      <media-rep kind="original-media" src="{fileurl(fx)}"/>')
    w('    </asset>')
    w(f'    <asset id="nl" name="NL dub" start="0s" hasVideo="1" hasAudio="1" '
      f'audioSources="1" audioChannels="2" format="r2" '
      f'duration="{rt(nl_d, nl_fps)}">')
    w(f'      <media-rep kind="original-media" src="{fileurl(nl)}"/>')
    w('    </asset>')
    w('  </resources>')
    w('  <library>')
    w('    <event name="F1 dub QC">')
    w(f'      <project name="{project}">')
    w(f'        <sequence format="r1" duration="{rt(tl_dur, tl_fps)}" '
      f'tcStart="0s" tcFormat="NDF" audioLayout="stereo" audioRate="48k">')
    w('          <spine>')
    w(f'            <asset-clip ref="bbc" name="BBC feed" offset="0s" '
      f'start="0s" duration="{rt(bbc_d, tl_fps)}" format="r1">')
    w(f'              <asset-clip ref="fx" lane="-1" name="FX" offset="0s" '
      f'start="0s" duration="{rt(fx_d, tl_fps)}" audioRole="effects"/>')
    for i, s in enumerate(segs, 1):
        tl_off, seg_len = s["ref_start"], s["ref_end"] - s["ref_start"]
        nl_in = (s["ref_start"] - s["offset"]) * nl_a
        if seg_len <= 0 or nl_in < 0:
            continue
        w(f'              <asset-clip ref="nl" lane="1" name="NL seg {i}" '
          f'offset="{rt(tl_off, tl_fps)}" start="{rt(nl_in, nl_fps)}" '
          f'duration="{rt(seg_len, tl_fps)}" format="r2" audioRole="dialogue">')
        w(f'                <adjust-transform position="{pip_pos[0]} {pip_pos[1]}" '
          f'scale="{pip_scale} {pip_scale}"/>')
        w('              </asset-clip>')
    w('            </asset-clip>')
    w('          </spine>')
    w('        </sequence>')
    w('      </project>')
    w('    </event>')
    w('  </library>')
    w('</fcpxml>')
    open(out_path, "w", encoding="utf-8").write("\n".join(L))
    print(f"wrote {out_path}  ({len(segs)} NL segments, timeline {tl_dur/60:.1f} min)")


def ensure_report(noads, bbc, report_path):
    """Use the report f1dub left behind, or regenerate it with a dubtail pass
    (video match against the BBC reference gives the same segment offsets)."""
    if os.path.exists(report_path):
        print(f"  report: {os.path.basename(report_path)} (hergebruik)")
        return report_path
    print("  report ontbreekt -> dubtail draaien voor de offsets (~30 min)...")
    scratch = os.path.join(TMP, "qc_sync.ac3")
    r = sh([sys.executable, "-u", os.path.join(HERE, "dubtail.py"),
            "--match", "video", "--fill", "--ref-lang", "eng",
            "--report", report_path, "-o", scratch, noads, bbc])
    if r.returncode != 0 or not os.path.exists(report_path):
        sys.exit("kon geen report genereren")
    return report_path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("round", type=int)
    ap.add_argument("--dir", default="F:/f1")
    a = ap.parse_args()

    nl_orig, bbc, fx, noads = f1dub.discover(a.round, a.dir)
    nl = noads or nl_orig
    if not (bbc and nl):
        sys.exit(f"kon ronde {a.round} niet vinden (bbc={bool(bbc)} nl={bool(nl)})")
    base = os.path.splitext(bbc)[0] + ".NL+FX.mkv"
    if not os.path.exists(base):
        sys.exit(f"finished output ontbreekt: {base}")

    # a readable project/round name from the noads filename
    stem = os.path.basename(nl)
    project = f"R{a.round:02d} " + stem.split(" - ")[1].replace("GP ", "") \
        if " - " in stem else f"R{a.round:02d}"
    project += " - cut check"

    qc = os.path.join(a.dir, f"_qc_r{a.round:02d}")
    os.makedirs(qc, exist_ok=True)
    print(f"round {a.round}: {project}")
    print(f"  BBC   {os.path.basename(bbc)}")
    print(f"  NL    {os.path.basename(nl)}")

    # FX decoded to WAV in the QC folder — Resolve won't link a bare .mka.
    # BBC/NL are referenced in place (.mkv links fine; F: is exFAT so no
    # hardlinks, and copying multi-GB clips per race is not worth it).
    fx_out = os.path.join(qc, f"r{a.round:02d}.fx.wav")
    if not os.path.exists(fx_out):
        print("  FX uit de finished output naar WAV...")
        sh(["ffmpeg", "-v", "error", "-y", "-i", base,
            "-map", "0:m:language:zxx", "-c:a", "pcm_s16le", fx_out], check=True)

    report = ensure_report(nl, bbc, os.path.splitext(base)[0] + ".report.json")

    out = os.path.join(qc, f"R{a.round:02d}_cutcheck.fcpxml")
    build(report, bbc, fx_out, nl, out, project, video_fps(bbc), video_fps(nl))
    print(f"klaar: {out}")


if __name__ == "__main__":
    main()
