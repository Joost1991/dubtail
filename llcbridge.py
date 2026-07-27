#!/usr/bin/env python3
"""llcbridge — verbind reclamevrij/qcplay met LosslessCut.

Zet de gedetecteerde reclameblokken (*.breaks.json) om naar een LosslessCut-
project (.llc) zodat de blokken voor-ingevuld op LosslessCuts tijdlijn staan
(waveform, thumbnails, sleepbare randen), en zet het bewerkte project weer
terug naar *.breaks.json voor de frame-exacte knip:

  python3 llcbridge.py to-llc "race.mkv"       # race.breaks.json -> race-proj.llc
  ... bewerken in LosslessCut (elk segment = één reclameblok) ...
  python3 llcbridge.py from-llc "race-proj.llc"   # -> race.breaks.json
  python3 reclamevrij.py "race.mkv" --breaks-from "race.breaks.json"

Laat het knippen aan reclamevrij over: LosslessCuts eigen export is keyframe-
gebonden (ook met de keyframe-cut-fix van sommige forks — die verschuift je
cutpunten naar keyframes, seconden ver bij open-GOP broadcastmateriaal), en
elke verschoven seconde race is verloren commentaar in de dub.

`from-llc` accepteert ook LosslessCuts CSV-export (start,eind,label per regel).
Alle segmenten in het project gelden als reclame, ongeacht hun label.
"""
import argparse
import json
import os
import re
import subprocess
import sys


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def breaks_path(video):
    return os.path.splitext(video)[0] + ".breaks.json"


def llc_path(video):
    # LosslessCut's own auto-save name for a project next to the media file
    return os.path.splitext(video)[0] + "-proj.llc"


def parse_llc(text):
    """Parse a .llc project. LosslessCut writes JSON5 (unquoted keys, single
    quotes, trailing commas); quote/strip those into strict JSON first."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    t = re.sub(r"//[^\n]*", "", text)                      # line comments
    t = re.sub(r"'((?:[^'\\]|\\.)*)'",
               lambda m: json.dumps(m.group(1)), t)        # 'str' -> "str"
    t = re.sub(r"([{,]\s*)([A-Za-z_]\w*)\s*:", r'\1"\2":', t)  # key: -> "key":
    t = re.sub(r",\s*([}\]])", r"\1", t)                   # trailing commas
    return json.loads(t)


def to_llc(video, reference=None, offset=0.0):
    """Without --reference: a plain project on the dub itself. With
    --reference (the BBC): the *reference* becomes the project's main file —
    its timeline is the output timeline (BBC intro and all) — the ad breaks
    are shifted onto it (ref = dub + offset; they land exactly on the
    output's FX-fill windows), and the dub plays as the synced PiP."""
    bp = breaks_path(video)
    if not os.path.exists(bp):
        sys.exit(f"{bp} ontbreekt — draai eerst qcplay --ads of "
                 f"reclamevrij --scan-only (of maak het met de hand)")
    breaks = json.load(open(bp))["ad_breaks"]
    shift = float(offset) if reference else 0.0
    proj = {"version": 2,
            "mediaFileName": os.path.basename(reference or video),
            "cutSegments": [{"start": round(float(a) + shift, 3),
                             "end": round(float(b) + shift, 3),
                             "name": f"reclame {i + 1}"}
                            for i, (a, b) in enumerate(breaks)]}
    if reference:
        # the losslesscut-dub fork opens this second file as a synced PiP:
        # PiP(dub) time = main(reference) time + this (negative) offset
        proj["dubView"] = {"referenceFileName": os.path.basename(video),
                           "referenceFilePath": os.path.abspath(video),
                           "offset": round(-float(offset), 3),
                           "cutPreview": False,
                           "exportView": False,
                           "swapped": False}
    out = llc_path(reference or video)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(proj, f, indent=2)           # strict JSON is valid JSON5
    print(f"geschreven: {out}  ({len(breaks)} blokken)\n"
          f"open '{os.path.basename(reference or video)}' in LosslessCut — "
          f"het project wordt ernaast gevonden (of: File > Load project)")
    return out


def from_llc(src, video=None):
    dub_view = None
    if src.lower().endswith(".csv"):
        segs = []
        for line in open(src, encoding="utf-8-sig"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0] and parts[1]:
                try:
                    segs.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    continue                   # header or label-only line
        media = None
    else:
        proj = parse_llc(open(src, encoding="utf-8").read())
        segs = [(float(s["start"]), float(s.get("end", 0)))
                for s in proj.get("cutSegments", [])]
        media = proj.get("mediaFileName")
        dub_view = proj.get("dubView")
    segs = sorted((a, b) for a, b in segs if b > a)
    if not segs:
        sys.exit(f"geen segmenten gevonden in {src}")

    if dub_view:
        # reference-as-main project: segments live on the reference timeline;
        # shift them back to dub time (offset is negative) and write the
        # breaks next to the dub — the PiP file — where reclamevrij needs them
        off = float(dub_view.get("offset") or 0.0)
        segs = [(a + off, b + off) for a, b in segs]
        candidates = ([video] if video else []) \
            + [dub_view.get("referenceFilePath"),
               os.path.join(os.path.dirname(src),
                            dub_view.get("referenceFileName") or "")]
        video = next((c for c in candidates if c and os.path.exists(c)), None)
    else:
        video = video or (os.path.join(os.path.dirname(src), media)
                          if media else None)
    if not video or not os.path.exists(video):
        sys.exit("kan de (dub)video niet vinden — geef hem mee met --video")
    dur = duration(video)
    out = breaks_path(video)
    with open(out, "w") as f:
        json.dump({"profile": None, "duration": round(dur, 2),
                   "ad_breaks": [[round(a, 3), round(b, 3)] for a, b in segs],
                   "edited_by": "losslesscut"}, f, indent=2)
    print(f"geschreven: {out}  ({len(segs)} blokken)\n"
          f"knippen:    python reclamevrij.py \"{video}\" --breaks-from \"{out}\"")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("to-llc", help="breaks.json -> LosslessCut-project")
    p1.add_argument("video", help="de video (met reclame); *.breaks.json ernaast")
    p1.add_argument("--reference", help="referentievideo (bv. de BBC-feed) die "
                                        "de losslesscut-dub fork als synced "
                                        "PiP naast de dub opent")
    p1.add_argument("--offset", type=float, default=0.0,
                    help="referentietijd = dubtijd + offset (seconden)")
    p2 = sub.add_parser("from-llc", help="LosslessCut-project/CSV -> breaks.json")
    p2.add_argument("project", help=".llc-project of CSV-export uit LosslessCut")
    p2.add_argument("--video", help="de bijbehorende video, als het project "
                                    "geen (vindbare) mediaFileName heeft")
    a = ap.parse_args()
    if a.cmd == "to-llc":
        to_llc(a.video, a.reference, a.offset)
    else:
        from_llc(a.project, a.video)


if __name__ == "__main__":
    main()
