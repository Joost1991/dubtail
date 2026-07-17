#!/usr/bin/env python3
"""Dubproject — run a whole series folder through Dubtail from a project.json.

A folder holds the dubs and references of one series plus a project.json
describing how they are processed. Running the project pairs the files,
syncs every new pair, optionally trims the reference intro, and records
what was done in a state file so renamed outputs are not redone.

project.json:
  {
    "reference": "The Replacements - *.mkv",   // glob for reference files
    "dub": "S02E*.mkv",                        // glob for dub files
    "pairing": "probe",         // "probe": match by audio correlation
                                // "episode": match SxxEyy in both names
    "options": {                // passed through to dubtail
      "match": "audio", "fill": false, "dub_lang": "nld",
      "dub_title": null, "ref_lang": null, "ref_title": null, "speed": null,
      "dub_track": null, "ref_track": null
    },
    "dub_default": true,        // dub track first + default in the MKV
    "trim_intro": true,         // cut the reference head before the first
    "trim_intro_min": 5.0       //   synced segment, if longer than this
  }

Pairing by probe correlates each dub against each reference (speed-corrected)
and only accepts a decisive winner — numbering differences between dub and
reference releases (NL E11 = EN E10) cannot mislead it. Files whose names
contain "-sync." are ignored as previous outputs.

Usage:
  python3 dubproject.py <folder> [--dry-run]
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dubtail as dt              # noqa: E402
from smartcut import smart_cut    # noqa: E402

STATE_NAME = ".dubtail.state.json"
SPEED_CANDIDATES = (1.0, 25 / 23.976, 23.976 / 25)


def discover(folder, patterns):
    """patterns: one glob or a list of globs (folders with mixed naming
    schemes need more than one). Previous outputs (*-sync.*) never count."""
    if isinstance(patterns, str):
        patterns = [patterns]
    hits = set()
    for p in patterns:
        hits.update(glob.glob(os.path.join(folder, p)))
    return sorted(p for p in hits
                  if "-sync." not in os.path.basename(p).lower())


def episode_key(name):
    m = re.search(r"[sS](\d+)\s*[eE](\d+)", os.path.basename(name))
    return (int(m.group(1)), int(m.group(2))) if m else None


def dub_stream(path, dub_lang, opts):
    """The dub stream dubtail will use for this file, given the project."""
    t = opts.get("dub_track")
    if t is not None:
        return int(t)
    return dt.pick_audio_stream(path, dt.lang_variants(dub_lang))[0]


def ref_stream(path, opts):
    """The reference stream dubtail will use, given the project."""
    t = opts.get("ref_track")
    if t is not None:
        return int(t)
    return dt.pick_ref_stream(path, opts.get("ref_lang"))[0]


class Prober:
    """Cached envelope extraction + correlation counting for pairing.

    Both sides read the stream dubtail will use when it runs the pair, rather
    than whichever comes first. Probing a stream the sync then ignores decides
    the pairing on audio that plays no part in it — an F1 reference carrying
    the broadcaster's commentary next to the world feed is exactly that case.
    Project-level options only: per-dub overrides are not known until a pair
    exists, and pairing is what creates one.
    """

    def __init__(self, dub_lang="nld", opts=None):
        self.tmp = tempfile.mkdtemp(prefix="dubproject-")
        self.cache = {}
        self.dub_lang = dub_lang
        self.opts = opts or {}

    def env(self, path, astream=0):
        key = (path, astream)          # a file can be probed on either stream
        if key not in self.cache:
            wav = os.path.join(self.tmp, f"{len(self.cache)}.wav")
            dt.extract_wav(path, wav, astream=astream)
            self.cache[key] = dt.onset_envelope(wav)
            os.unlink(wav)
        return self.cache[key]

    def dub_env(self, path):
        return self.env(path, dub_stream(path, self.dub_lang, self.opts))

    def ref_env(self, path):
        return self.env(path, ref_stream(path, self.opts))

    def count(self, dub, ref):
        """Reliable correlation windows between a dub and a reference,
        best over common speed factors (PAL and friends)."""
        e_ref = self.ref_env(ref)
        best = 0
        e_dub = self.dub_env(dub)
        for f in SPEED_CANDIDATES:
            e = dt.stretch_env(e_dub, f) if f != 1.0 else e_dub
            rows = dt.offset_curve(e, e_ref, step_s=30.0)
            if len(rows):
                m = (rows[:, 3] > dt.MARGIN_MIN) & (rows[:, 2] > dt.PEAK_MIN)
                best = max(best, int(m.sum()))
        return best


def pair_files(refs, dubs, mode, dub_lang="nld", opts=None):
    """-> (pairs [(dub, ref)], unmatched_refs, unmatched_dubs)"""
    pairs = []
    if mode == "episode":
        by_key = {episode_key(d): d for d in dubs if episode_key(d)}
        for r in refs:
            d = by_key.pop(episode_key(r), None)
            if d:
                pairs.append((d, r))
        rest_r = [r for r in refs if r not in {p[1] for p in pairs}]
        return pairs, rest_r, list(by_key.values())

    prober = Prober(dub_lang, opts)
    free = list(dubs)
    rest_r = []
    for r in refs:
        scores = sorted(((prober.count(d, r), d) for d in free), reverse=True)
        if not scores:
            rest_r.append(r)
            continue
        (n1, d1), n2 = scores[0], (scores[1][0] if len(scores) > 1 else 0)
        # decisive winner only: enough evidence and a clear gap to the rest
        if n1 >= 8 and n1 >= 2 * max(n2, 1):
            pairs.append((d1, r))
            free.remove(d1)
            print(f"  probe: {os.path.basename(r)} <- "
                  f"{os.path.basename(d1)} ({n1} windows, runner-up {n2})")
        else:
            rest_r.append(r)
            print(f"  probe: {os.path.basename(r)}: no decisive match "
                  f"(best {n1}, runner-up {n2})")
    return pairs, rest_r, free


def verify_offset(output, ref, dub_lang, expected, opts=None):
    """Correlate the dub track of a finished file against the reference;
    the offset must equal `expected` (the trim point). -> max deviation (s)

    The reference side is read on the stream dubtail synced against, not on
    whichever comes first: measuring against audio the sync never saw answers
    a question nobody asked.
    """
    tmp = tempfile.mkdtemp(prefix="dubverify-")
    # the dub track inside the output, which dubtail tagged with dub_lang
    idx = dt.pick_audio_stream(output, dt.lang_variants(dub_lang))[0]
    w_out, w_ref = os.path.join(tmp, "o.wav"), os.path.join(tmp, "r.wav")
    dt.extract_wav(output, w_out, astream=idx)
    dt.extract_wav(ref, w_ref, astream=ref_stream(ref, opts or {}))
    rows = dt.offset_curve(dt.onset_envelope(w_out), dt.onset_envelope(w_ref),
                           step_s=30.0)
    conf = rows[(rows[:, 3] > dt.MARGIN_MIN) & (rows[:, 2] > dt.PEAK_MIN)]
    if not len(conf):
        return None
    return float(np.abs((conf[:, 1] - conf[:, 0]) - expected).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", help="series folder containing project.json")
    ap.add_argument("--dry-run", action="store_true",
                    help="pair and plan only; do not process anything")
    args = ap.parse_args()
    folder = args.folder.rstrip("/")

    with open(os.path.join(folder, "project.json")) as f:
        proj = json.load(f)
    opts = proj.get("options", {})
    lang = (opts.get("dub_lang") or "nld").lower()

    state_path = os.path.join(folder, STATE_NAME)
    state = {"done": []}
    if os.path.exists(state_path):
        with open(state_path) as f:
            state = json.load(f)
    done_dubs = {e["dub"] for e in state["done"]}
    done_refs = {e["ref"] for e in state["done"]}

    refs = [r for r in discover(folder, proj["reference"])
            if os.path.basename(r) not in done_refs]
    dubs = [d for d in discover(folder, proj["dub"])
            if os.path.basename(d) not in done_dubs]
    print(f"{len(refs)} new reference(s), {len(dubs)} unprocessed dub(s)")
    if not refs:
        for d in dubs:
            print(f"  no reference yet for: {os.path.basename(d)}")
        return

    pairs, un_refs, un_dubs = pair_files(refs, dubs, proj.get("pairing", "probe"),
                                         lang, opts)
    for r in un_refs:
        print(f"  no dub for: {os.path.basename(r)}")
    for d in un_dubs:
        print(f"  no reference yet for: {os.path.basename(d)}")

    for dub, ref in pairs:
        out = os.path.splitext(ref)[0] + f".{lang}-sync.mkv"
        rep = os.path.splitext(out)[0] + ".report.json"
        print(f"\n=== {os.path.basename(dub)} -> {os.path.basename(out)}")
        if args.dry_run:
            print("    (dry run)")
            continue

        cmd = [sys.executable, os.path.join(HERE, "dubtail.py"), dub, ref,
               "-o", out, "--report", rep]
        flag = {"match": "--match", "dub_lang": "--dub-lang",
                "dub_title": "--dub-title", "ref_lang": "--ref-lang",
                "ref_title": "--ref-title", "speed": "--speed",
                "dub_track": "--dub-track", "ref_track": "--ref-track",
                "bitrate": "-b"}
        # per-dub overrides, e.g. different commentators per race
        pair_opts = {**opts,
                     **proj.get("overrides", {}).get(os.path.basename(dub), {})}
        for k, v in pair_opts.items():
            if k == "fill":
                if v:
                    cmd.append("--fill")
            elif v is not None and k in flag:
                cmd += [flag[k], str(v)]
        if proj.get("dub_default"):
            cmd.append("--dub-default")
        subprocess.run(cmd, check=True)

        entry = {"dub": os.path.basename(dub), "ref": os.path.basename(ref),
                 "output": os.path.basename(out)}
        with open(rep) as f:
            report = json.load(f)
        cut = report["segments"][0]["ref_start"]
        if proj.get("trim_intro") and cut >= proj.get("trim_intro_min", 5.0):
            print(f"    trimming intro: first {cut:.3f}s of the reference")
            tmp_out = out + ".tmp.mkv"
            smart_cut(out, cut, tmp_out)
            os.replace(tmp_out, out)
            dev = verify_offset(out, ref, lang, cut, pair_opts)
            if dev is None or dev > 0.05:
                sys.exit(f"    trim verification FAILED (max deviation "
                         f"{dev and f'{1000 * dev:.0f}ms'}) — output kept "
                         f"for inspection, not recorded as done")
            print(f"    trim verified: max deviation {1000 * dev:.0f}ms")
            entry["trimmed_at"] = round(cut, 3)
            entry["trim_verified_ms"] = round(1000 * dev)

        state["done"].append(entry)
        with open(state_path, "w") as f:
            json.dump(state, f, indent=2)
    print("\nproject up to date" if not args.dry_run else "\ndry run complete")


if __name__ == "__main__":
    main()
