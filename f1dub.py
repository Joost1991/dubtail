#!/usr/bin/env python3
"""f1dub — one command to turn a raw RTL GP F1 broadcast into a dubbed archive.

Per race there are three sources:

  NL   the RTL GP broadcast (Dutch commentary, with picture-in-picture ad
       breaks, cut differently from the world feed)
  BBC  the clean high-quality race video (the reference that stays intact)
  FX   the world-feed effects audio (engine sound, no commentary), used to
       fill the stretches the Dutch feed does not cover

This wraps the whole chain into a single call:

  1. reclamevrij.py   strip the RTL GP ad breaks out of the NL feed
  2. dubtail (pass 1)  align FX onto the BBC timeline -> a reference that
                       carries BBC video + an FX audio track
  3. dubtail (pass 2)  place the Dutch commentary onto that reference, filling
                       its gaps (removed ads, intro, outro) with the FX track
  4. AV1 encode        only if the BBC source is still H.264; if it is already
                       AV1, pass 2 stream-copied it and the job is done

Run it on the H.264 source *before* your AV1 encode: dubtail only ever decodes
the video to match on it, and H.264 decodes far faster than AV1. Point step 4
at your usual av1_nvenc settings and the encode you were doing anyway becomes
the last step, now carrying the Dutch and FX tracks.

Usage:
  python3 f1dub.py 1                        # auto-find round 1 in --dir
  python3 f1dub.py --nl a.mkv --bbc b.mkv --fx c.mkv -o out.mkv
  python3 f1dub.py 3 --no-av1 --keep-temp   # stop after dubtail, keep scratch

Note on exit codes: dubtail's self-verification builds a full-length STFT and
can run out of memory on a two-hour race under a loaded machine — but only
*after* it has already written the muxed output. This wrapper therefore judges
each dubtail step by its output file (present, right duration), not its exit
code, and warns when the verification did not complete.
"""
import argparse
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# The user's AV1 settings (step 4), from their own encode command. Video is
# re-encoded, every audio track copied through untouched.
AV1_VIDEO = ["-c:v", "av1_nvenc", "-preset", "p7", "-tune", "hq",
             "-rc", "vbr", "-cq", "37", "-b:v", "0", "-pix_fmt", "p010le",
             "-g", "240", "-rc-lookahead", "32", "-spatial-aq", "1"]


def sh(cmd, **kw):
    print("  $", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    return subprocess.run(cmd, **kw)


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def video_codec(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=codec_name", "-of",
                        "csv=p=0", path], capture_output=True, text=True)
    return r.stdout.strip()


def one_match(pattern, exclude=()):
    """Exactly one file matching `pattern`, minus any whose name contains an
    `exclude` substring. Returns the path, or None (with a printed reason)."""
    hits = [h for h in glob.glob(pattern)
            if not any(x in os.path.basename(h) for x in exclude)
            and os.path.getsize(h) > 0]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        print(f"    no match for {pattern}")
    else:
        print(f"    ambiguous ({len(hits)}) for {pattern}:")
        for h in hits:
            print(f"      {os.path.basename(h)}")
    return None


def discover(round_no, d):
    """Best-effort: find the NL / BBC / FX files for a round by its number.
    Naming differs per source, so this globs by the round number only and
    prints what it resolved. Anything it cannot pin down must be passed
    explicitly with --nl/--bbc/--fx."""
    nn = f"{round_no:02d}"
    # NL: "01x02 - GP Australie 2011 - Race.mkv"
    nl = one_match(os.path.join(d, f"{nn}x02*.mkv"),
                   exclude=(".noads", ".NL+FX", ".part", ".dubbed"))
    # BBC: prefer the race chapter ("...x264...Chapter_02.mkv") over the full
    # broadcast; else any x264; else the already-encoded "...av1.mkv".
    bbc = (one_match(os.path.join(d, f"Formula1.2011.Round{nn}.*x264*Chapter*.mkv"),
                     exclude=("NL+FX",))
           or one_match(os.path.join(d, f"Formula1.2011.Round{nn}.*x264*.mkv"),
                        exclude=("NL+FX",))
           or one_match(os.path.join(d, f"Formula1.2011.Round{nn}.*av1*.mkv"),
                        exclude=("NL+FX",)))
    # FX: "Formula 1 2011 - Round 01 - ... Grand Prix ....mkv"
    fx = one_match(os.path.join(d, f"Formula 1 2011 - Round {nn} *.mkv"))
    # a pre-cut noads, if the NL original has been removed to save space
    noads = one_match(os.path.join(d, f"{nn}x02*.noads.mkv"))
    return nl, bbc, fx, noads


def dubtail_step(name, dub, ref, out, extra, report):
    """Run one dubtail pass and judge it by its output, not its exit code
    (see the module docstring). Returns True if `out` looks complete."""
    print(f"\n=== {name} ===")
    cmd = [sys.executable, "-u", os.path.join(HERE, "dubtail.py"),
           "--match", "video", "--fill", *extra,
           "--report", report, "-o", out, dub, ref]
    r = sh(cmd)
    ref_dur, out_dur = duration(ref), duration(out)
    ok = os.path.exists(out) and out_dur > 0 and abs(out_dur - ref_dur) < 2.0
    if r.returncode != 0:
        if ok:
            print(f"  ! dubtail exited {r.returncode} but the output is "
                  f"complete ({out_dur:.0f}s vs ref {ref_dur:.0f}s) — most "
                  f"likely the self-verification ran out of memory after "
                  f"muxing. Continuing.")
        else:
            print(f"  x dubtail failed ({r.returncode}) and {out} is missing "
                  f"or wrong length ({out_dur:.0f}s vs ref {ref_dur:.0f}s).")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("round", nargs="?", type=int,
                    help="round number, for auto-discovery in --dir")
    ap.add_argument("--dir", default="F:/f1", help="folder to search")
    ap.add_argument("--nl", help="RTL GP broadcast (overrides discovery)")
    ap.add_argument("--bbc", help="BBC race video / reference")
    ap.add_argument("--fx", help="world-feed FX audio")
    ap.add_argument("-o", "--output", help="final file (default: alongside BBC)")
    ap.add_argument("--dub-title", default="RTL GP (Olav Mol)")
    ap.add_argument("--bbc-title",
                    default="BBC One HD (Martin Brundle - David Coulthard)")
    ap.add_argument("--no-av1", action="store_true",
                    help="stop after dubtail; do not AV1-encode an H.264 result")
    ap.add_argument("--keep-temp", action="store_true")
    a = ap.parse_args()

    nl, bbc, fx = a.nl, a.bbc, a.fx
    predone = None                       # a pre-cut noads (NL original may be gone)
    if a.round is not None:
        print(f"discovering round {a.round} in {a.dir} ...")
        dnl, dbbc, dfx, dnoads = discover(a.round, a.dir)
        nl, bbc, fx, predone = nl or dnl, bbc or dbbc, fx or dfx, dnoads
    if nl and not predone:
        cand = os.path.splitext(nl)[0] + ".noads.mkv"
        predone = cand if os.path.exists(cand) else None
    # the NL original OR an already-cut noads satisfies the "NL" requirement
    missing = [n for n, v in (("NL/noads", nl or predone),
                              ("BBC", bbc), ("FX", fx)) if not v]
    if missing:
        sys.exit(f"could not resolve: {', '.join(missing)}. "
                 f"Pass them with --nl/--bbc/--fx.")
    for label, p in (("NL ", nl or f"(origineel weg; noads: {predone})"),
                     ("BBC", bbc), ("FX ", fx)):
        print(f"  {label} {p}")

    base = a.output or os.path.splitext(bbc)[0] + ".NL+FX.mkv"
    stem = os.path.splitext(base)[0]
    ref = stem + ".__ref.mkv"
    dubbed = base if a.no_av1 or video_codec(bbc) == "av1" else stem + ".__h264.mkv"
    scratch = stem + ".__report.json"
    report = stem + ".report.json"    # pass-2 report, kept (drives QC tooling)

    # 1. strip ads (reuse an already-cut noads if present; else cut the NL)
    if predone:
        print(f"\n=== 1. reclame (hergebruik {os.path.basename(predone)}) ===")
        noads = predone
    else:
        noads = stem + ".__noads.mkv"
        print("\n=== 1. reclame verwijderen ===")
        if sh([sys.executable, os.path.join(HERE, "reclamevrij.py"),
               nl, "-o", noads]).returncode != 0:
            sys.exit("reclamevrij failed")

    # 2. FX -> BBC timeline
    if not dubtail_step("2. FX op BBC-tijdlijn", fx, bbc, ref,
                        ["--dub-lang", "zxx", "--dub-title", "FX",
                         "--ref-lang", "eng", "--ref-title", a.bbc_title],
                        scratch):
        sys.exit("pass 1 produced no usable reference")

    # 3. NL -> BBC+FX reference
    if not dubtail_step("3. NL dub op referentie", noads, ref, dubbed,
                        ["--dub-default", "--dub-lang", "nld",
                         "--dub-title", a.dub_title,
                         "--ref-lang", "zxx", "--ref-title", "FX"],
                        report):
        sys.exit("pass 2 produced no usable output")

    # 4. AV1 encode, only if we are not already AV1
    if dubbed != base:
        print("\n=== 4. AV1-encode ===")
        if sh(["ffmpeg", "-y", "-i", dubbed, "-v", "error", "-stats",
               "-map", "0:v:0", "-map", "0:a", *AV1_VIDEO, "-c:a", "copy",
               base]).returncode != 0:
            sys.exit("AV1 encode failed")

    if not a.keep_temp:
        for t in (ref, scratch, dubbed if dubbed != base else None,
                  noads if not predone else None):   # keep a reused noads
            if t and os.path.exists(t):
                os.remove(t)

    print(f"\nklaar: {base}")
    dur = duration(base)
    print(f"  {video_codec(base)} video + NL (default) + FX, {dur/60:.1f} min")


if __name__ == "__main__":
    main()
