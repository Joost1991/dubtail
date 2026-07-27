#!/usr/bin/env python3
"""f1dub — one command to turn a raw RTL GP F1 broadcast into a dubbed archive.

Per race there are three sources:

  NL   the RTL GP broadcast (Dutch commentary, with picture-in-picture ad
       breaks, cut differently from the world feed)
  BBC  the clean high-quality race video (the reference that stays intact)
  FX   the world-feed effects audio (engine sound, no commentary), used to
       fill the stretches the Dutch feed does not cover

This wraps the whole chain into a single call:

  0. whisper           transcribe the NL feed, so each ad break can be cut on
                       the commentator's speech edge instead of on the moment
                       the ad graphic appears (his "welkom terug bij RTL GP"
                       stays, the jingle in front of it goes)
  1. reclamevrij.py    strip the RTL GP ad breaks out of the NL feed, and write
                       the seam positions next to the result
  2. dubtail (pass 1)  align FX onto the BBC timeline -> a reference that
                       carries BBC video + an FX audio track
  3. dubtail (pass 2)  place the Dutch commentary onto that reference, pinning
                       each segment edge to a known seam, and filling its gaps
                       (removed ads, intro, outro) with the FX track
  4. AV1 encode        only if the BBC source is still H.264; if it is already
                       AV1, pass 2 stream-copied it and the job is done
  5. seam check        transcribe both sides of every break and report whether
                       any speech leaked into a gap or was clipped going in

Each of those steps exists because skipping it produced something audible: ads
cut on the graphic clip the commentator, segment edges placed by matching alone
leak his return greeting into the gap, and a gap fill at the world feed's own
level jumps ~10dB above the dub. They are defaults, not options, so a later
race cannot quietly lose one.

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
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# faster-whisper-xxl, used twice: to find the exact speech edges of each ad
# break, and afterwards to prove every seam came out clean.
WHISPER = os.environ.get("FASTER_WHISPER_XXL") or \
    r"C:\Users\ms\IdeaProjects\subtitler\Faster-Whisper-XXL\faster-whisper-xxl.exe"
# --beep_off: it beeps after every run, and a seam check makes a dozen of them
WHISPER_FLAGS = ["--language", "nl", "--vad_filter", "false",
                 "--beep_off", "-v", "false"]

# The user's AV1 settings (step 4), from their own encode command. Video is
# re-encoded, every audio track copied through untouched.
AV1_VIDEO = ["-c:v", "av1_nvenc", "-preset", "p7", "-tune", "hq",
             "-rc", "vbr", "-cq", "37", "-b:v", "0", "-pix_fmt", "p010le",
             "-g", "240", "-rc-lookahead", "32", "-spatial-aq", "1"]


TMP = "F:/f1/_tmp"        # keep scratch off the chronically-full system drive


def sh(cmd, quiet=False, **kw):
    if not quiet:
        print("  $", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    env = {**os.environ, "TMP": TMP, "TEMP": TMP}
    return subprocess.run(cmd, env=env, **kw)


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def audio_tracks(path):
    """-> [(absolute stream index, language)] for every audio stream."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a",
                        "-show_entries", "stream=index:stream_tags=language",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    out = []
    for line in r.stdout.strip().splitlines():
        parts = line.split(",")
        if parts and parts[0].strip().isdigit():
            out.append((int(parts[0]),
                        parts[1].strip().lower() if len(parts) > 1 else ""))
    return out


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


def parse_srt(path):
    """-> [(start_s, end_s, text)]."""
    out = []
    for blk in re.split(r"\n\s*\n", open(path, encoding="utf-8-sig").read().strip()):
        m = re.search(r"(\d\d):(\d\d):(\d\d)[,.](\d\d\d)\s*-->\s*"
                      r"(\d\d):(\d\d):(\d\d)[,.](\d\d\d)", blk)
        if not m:
            continue
        g = list(map(int, m.groups()))
        out.append((g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000,
                    g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000,
                    " ".join(blk.split("\n")[2:]).strip()))
    return out


def transcribe(src, srt_path, model="large-v2", window=None):
    """Transcribe `src` (optionally just a [start, dur] window) to `srt_path`.
    Re-uses an existing transcript: a full race takes minutes."""
    if os.path.exists(srt_path) and window is None:
        print(f"  transcript: {os.path.basename(srt_path)} (hergebruik)")
        return srt_path
    if not os.path.exists(WHISPER):
        return None
    work, tmp_wav = src, None
    if window is not None:
        tmp_wav = os.path.join(TMP, "_seam.wav")
        sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{window[0]:.2f}",
            "-t", f"{window[1]:.2f}", "-i", src, "-map", "0:a:0", "-ac", "1",
            "-ar", "16000", "-c:a", "pcm_s16le", tmp_wav],
           quiet=True, check=True)
        work = tmp_wav
    outdir = os.path.dirname(os.path.abspath(srt_path)) or "."
    r = sh([WHISPER, work, "--model", model, *WHISPER_FLAGS,
            "--output_format", "srt", "--output_dir", outdir],
           quiet=window is not None, capture_output=True)
    produced = os.path.join(outdir,
                            os.path.splitext(os.path.basename(work))[0] + ".srt")
    # Judge it by the transcript, not by the exit code — same rule this wrapper
    # already applies to dubtail. A long run has been seen to write a complete
    # SRT and still exit non-zero, and throwing that away silently cost a race
    # its speech-accurate cuts.
    if not os.path.exists(produced):
        tail = (r.stderr or b"")[-300:].decode("utf-8", "replace").strip()
        print(f"  ! whisper gaf geen transcript (exit {r.returncode}); "
              f"verwacht: {produced}" + (f"\n    {tail}" if tail else ""))
        return None
    if r.returncode != 0:
        print(f"  transcript is er wel, ondanks exit {r.returncode} — "
              f"wordt gebruikt")
    if os.path.abspath(produced) != os.path.abspath(srt_path):
        os.replace(produced, srt_path)
    return srt_path


def check_seams(output, report_path, dub_astream=0, slack=0.05):
    """Prove each ad break came out clean, and print the marks to review.

    Every way this goes wrong is audible, and each has its own signature in the
    transcript:

      LEK          speech starts after the gap does — the return greeting plays
                   in front of the fill and is then cut off
      VOOR HET GAT the last thing before the gap *is* the return greeting, so
                   the whole "welkom terug" landed on the wrong side
      AFGEKAPT     the last utterance runs past the gap start, clipping the
                   commentator mid-word going in
      START WEG    the return does not begin with a greeting although the ones
                   around it do — its first word was swallowed by the fill

    This transcribes a window around every seam and reports what is actually on
    each side, so a race can be signed off without scrubbing it by hand.
    """
    gaps = []
    if report_path and os.path.exists(report_path):
        rep = json.load(open(report_path))
        gaps = [(a, b) for a, b in rep.get("ref_silent", []) if b - a > 30]
    if not gaps:
        print("  geen report naast deze race: de knip is dan niet te herleiden, "
              "dus er valt niets te controleren. Draai f1dub opnieuw.")
        return []
    if not os.path.exists(WHISPER):
        print("  whisper niet gevonden — naadcontrole overgeslagen")
        return []
    print(f"\n=== naadcontrole ({len(gaps)} reclameblokken) ===")
    rows = []
    for i, (g0, g1) in enumerate(gaps, 1):
        lead = last = back = ""
        leak = clipped = False
        p = transcribe(output, os.path.join(TMP, f"_seam_in{i}.srt"),
                       window=(max(0, g0 - 8), 9.5))
        if p:
            segs = [(s + g0 - 8, e + g0 - 8, t) for s, e, t in parse_srt(p)]
            after = [x for x in segs if x[0] > g0 + slack]
            leak = bool(after)
            prev = [x for x in segs if x[0] <= g0 + slack]
            if prev:
                last = prev[-1][2]
                clipped = prev[-1][1] > g0 + slack
            lead = after[0][2] if after else ""
        p = transcribe(output, os.path.join(TMP, f"_seam_ut{i}.srt"),
                       window=(max(0, g1 - 1.5), 9.0))
        if p:
            segs = [(s + g1 - 1.5, e + g1 - 1.5, t) for s, e, t in parse_srt(p)]
            nxt = [x for x in segs if x[1] > g1]
            back = nxt[0][2] if nxt else ""
        # whisper mangles the station name ("RTLGP", "het TLGP", "VTLGP"), so
        # match on the greeting itself, which it hears reliably
        greet = re.compile(r"welkom\s+terug", re.I)
        if leak:
            status = "LEK"
        elif greet.search(last):
            status = "VOOR HET GAT"
        elif clipped:
            status = "AFGEKAPT"
        else:
            status = "OK" if greet.search(back) else "START WEG?"
        rows.append((i, g0, g1, status, last, back, lead))
        print(f"  gat {i}  {hms(g0)} -> {hms(g1)}   [{status}]")
        print(f"      laatste voor : {last[:70]}")
        if leak:
            print(f"      LEKT IN GAT  : {lead[:70]}")
        print(f"      eerste terug : {back[:70]}")
    bad = [r for r in rows if r[3] != "OK"]
    print(f"\n  {len(rows) - len(bad)}/{len(rows)} naden schoon"
          + (f" — CONTROLEER: {', '.join('gat %d' % r[0] for r in bad)}" if bad else ""))
    return rows


def hms(s):
    return f"{int(s)//3600}:{int(s)%3600//60:02d}:{int(s)%60:02d}"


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
    ap.add_argument("--no-whisper", action="store_true",
                    help="cut on the yellow-PiP edges only, without refining "
                         "them to the commentator's speech")
    ap.add_argument("--no-check", action="store_true",
                    help="skip the closing seam check")
    ap.add_argument("--check-only", action="store_true",
                    help="do not build anything: run the seam check on a race "
                         "that is already finished (audits the back catalogue)")
    ap.add_argument("--refit", nargs="?", const="auto", metavar="FINISHED",
                    help="rebuild the NL track on top of a race that is already "
                         "finished, reusing its video, its BBC track and its FX "
                         "track. Skips the FX alignment and the AV1 encode "
                         "entirely — the picture is copied, not re-encoded. Use "
                         "this to re-cut the back catalogue; writes "
                         "'.NL+FX.refit.mkv' so the original stays put")
    ap.add_argument("--noads-width", type=int, default=640,
                    help="width of the cut NL video (default 640): it is only "
                         "ever matched on and then discarded, so 1080p is "
                         "wasted encode time and disk")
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
    # --refit takes its picture, BBC track and FX from a finished race, so no
    # separate FX source is needed and nothing has to be aligned or encoded again
    finished = None
    if a.refit:
        finished = (a.refit if a.refit != "auto"
                    else os.path.splitext(bbc)[0] + ".NL+FX.mkv" if bbc else None)
        if not (finished and os.path.exists(finished)):
            sys.exit(f"--refit: geen afgeronde race gevonden ({finished})")
        print(f"  REFIT op {os.path.basename(finished)}")

    # the NL original OR an already-cut noads satisfies the "NL" requirement
    need = [("NL/noads", nl or predone), ("BBC", bbc)]
    if not finished:
        need.append(("FX", fx))
    missing = [n for n, v in need if not v]
    if missing:
        sys.exit(f"could not resolve: {', '.join(missing)}. "
                 f"Pass them with --nl/--bbc/--fx.")
    for label, p in (("NL ", nl or f"(origineel weg; noads: {predone})"),
                     ("BBC", bbc), ("FX ", finished or fx)):
        print(f"  {label} {p}")

    base = a.output or os.path.splitext(bbc)[0] + \
        (".NL+FX.refit.mkv" if finished else ".NL+FX.mkv")
    stem = os.path.splitext(base)[0]

    if a.check_only:
        rep = stem + ".report.json"
        if not (os.path.exists(base) and os.path.exists(rep)):
            sys.exit(f"niets te controleren: {os.path.basename(base)} of het "
                     f"report ontbreekt")
        rows = check_seams(base, rep)
        print("\ncontrolepunten: " +
              "  ".join(f"{hms(r[1])}/{hms(r[2])}" for r in rows))
        return
    ref = stem + ".__ref.mkv"
    dubbed = base if (finished or a.no_av1 or video_codec(bbc) == "av1") \
        else stem + ".__h264.mkv"
    scratch = stem + ".__report.json"
    report = stem + ".report.json"    # pass-2 report, kept (drives QC tooling)

    # 1. strip ads (reuse an already-cut noads if present; else cut the NL)
    if predone:
        print(f"\n=== 1. reclame (hergebruik {os.path.basename(predone)}) ===")
        noads = predone
    else:
        noads = os.path.splitext(nl)[0] + ".noads.mkv"
        print("\n=== 1. reclame verwijderen ===")
        # Transcribe first: the yellow-PiP detector finds *where* a break is,
        # but its edges sit on the graphic. The transcript puts each cut on the
        # commentator's speech edge instead, so his wind-down stays and the
        # jingle goes. Kept next to the source — it is worth minutes to make.
        srt = None if a.no_whisper else transcribe(
            nl, os.path.splitext(nl)[0] + ".srt")
        if srt is None and not a.no_whisper:
            # Falling through to PiP-only edges quietly produces a race that
            # looks finished and is not: the commentator gets clipped at every
            # break. Cutting on the graphic is a deliberate choice, so make it
            # one — say so and stop.
            sys.exit("geen transcript, dus de knippen zouden op het "
                     "reclamebeeld landen in plaats van op Olavs stem. "
                     "Herstel whisper, of kies dat bewust met --no-whisper.")
        cmd = [sys.executable, os.path.join(HERE, "reclamevrij.py"), nl,
               "-o", noads, "--scale", str(a.noads_width)]
        if srt:
            cmd += ["--whisper", srt]
        if sh(cmd).returncode != 0:
            sys.exit("reclamevrij failed")
    joins = os.path.splitext(noads)[0] + ".joins.json"
    if not os.path.exists(joins):
        print(f"  ! {os.path.basename(joins)} ontbreekt — segmentranden worden "
              f"niet op de knip vastgezet (kan de terugkomst laten lekken)")
        joins = None

    # 2. the reference: BBC picture + BBC track + FX, on the BBC timeline
    if finished:
        # a finished race already *is* that reference — its FX was aligned once
        # and its picture is the encode we want to keep. Only its NL track is
        # being replaced, so it is dropped here and re-made in step 3.
        print(f"\n=== 2. referentie uit {os.path.basename(finished)} "
              f"(geen FX-uitlijning, geen her-encode) ===")
        # map by resolved index: ffmpeg will not parse an optional language
        # selector ("0:m:language:eng?"), and the NL track has to be left out
        # by name because it is the one being replaced
        keep = [i for i, lang in audio_tracks(finished) if lang != "nld"]
        if not keep:
            sys.exit(f"{os.path.basename(finished)} heeft geen BBC/FX-sporen")
        maps = ["-map", "0:v:0"]
        for i in keep:
            maps += ["-map", f"0:{i}"]
        if sh(["ffmpeg", "-y", "-v", "error", "-i", finished, *maps,
               "-c", "copy", ref]).returncode != 0:
            sys.exit("kon de referentie niet uit de afgeronde race halen")
    elif not dubtail_step("2. FX op BBC-tijdlijn", fx, bbc, ref,
                          ["--dub-lang", "zxx", "--dub-title", "FX",
                           "--ref-lang", "eng", "--ref-title", a.bbc_title],
                          scratch):
        sys.exit("pass 1 produced no usable reference")

    # 3. NL -> BBC+FX reference. --snap-joins is what keeps the seams exact:
    # matching places a segment edge up to 1.5s off, which either leaks the
    # return greeting into the ad gap or clips the last word going in.
    extra3 = ["--dub-default", "--dub-lang", "nld",
              "--dub-title", a.dub_title,
              "--ref-lang", "zxx", "--ref-title", "FX"]
    if joins:
        extra3 += ["--snap-joins", joins]
    if not dubtail_step("3. NL dub op referentie", noads, ref, dubbed,
                        extra3, report):
        sys.exit("pass 2 produced no usable output")

    # 4. AV1 encode, only if we are not already AV1
    if dubbed != base:
        print("\n=== 4. AV1-encode ===")
        if sh(["ffmpeg", "-y", "-i", dubbed, "-v", "error", "-stats",
               "-map", "0:v:0", "-map", "0:a", *AV1_VIDEO, "-c:a", "copy",
               base]).returncode != 0:
            sys.exit("AV1 encode failed")

    if not a.keep_temp:
        # the noads is kept now: at --noads-width it is small, and it carries
        # the .joins.json that any re-render of this race needs
        for t in (ref, scratch, dubbed if dubbed != base else None):
            if t and os.path.exists(t):
                os.remove(t)

    # 5. prove the seams: a race is not done until every break is checked, and
    # checking it by hand is what gets skipped
    rows = [] if a.no_check else check_seams(base, report)

    print(f"\nklaar: {base}")
    dur = duration(base)
    print(f"  {video_codec(base)} video + NL (default) + FX, {dur/60:.1f} min")
    if rows:
        print("  controlepunten: " +
              "  ".join(f"{hms(r[1])}/{hms(r[2])}" for r in rows))


if __name__ == "__main__":
    main()
