#!/usr/bin/env python3
"""Dubtail — slot a dub or commentary track neatly into a reference video.

Two sources of the same episode or race are rarely cut identically: intros,
ad breaks and outros differ, and sometimes the dub runs faster (PAL speedup).
Dubtail works out which piece of dub audio belongs where in the reference and
puts it there — like a dovetail joint.

How it works:
  1. Extract mono 16kHz audio from both files (ffmpeg).
  2. Matching signal: onset envelopes in the music band (--match audio,
     robust against different voices) or motion envelopes from the video
     (--match video, for sports where the audio is too monotonous).
  3. Windowed cross-correlation -> offset curve (t_ref - t_dub per window).
  4. Detect a speed difference (PAL speedup etc.); correct it with atempo.
  5. Cluster the curve into plateaus + change-point detection -> segments;
     jumps = differing cuts (intro / ad breaks / outro).
  6. Video arbitration: every offset jump must be confirmed by the frames.
     A chronology filter throws out replays and post-race analysis.
  7. Segment edges via evidence optimisation (image + audio per 0.2s slot).
  8. Render the dub at full quality onto the reference timeline, optionally
     fill gaps with the original audio (--fill), encode AC3 and mux.
  9. Verify: residual offset of the output against the reference.

Note on naming: internally the dub track is called "nl" and the reference
"en" (this tool grew out of syncing Dutch dubs onto English sources). Both
sides accept any language.

Usage:
  python3 dubtail.py <dub_file> <reference_file> [options]
"""
import argparse
import atexit
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, fftconvolve, resample_poly, medfilt

SR = 16000
NFFT = 1024
HOP = 256
FRATE = SR / HOP          # 62.5 envelope frames per second

WIN_S = 15.0              # window for the global offset search
STEP_S = 5.0
MARGIN_MIN = 0.12         # minimum peak margin before trusting a window
PEAK_MIN = 0.30
PLATEAU_JUMP = 0.35       # offset jump (s) that starts a new plateau
SPEED_TOL = 3e-4          # relative speed deviation above which we correct
EDGE_NCC_MIN = 0.20       # local correlation needed to extend a plateau edge
FADE_S = 0.02             # in/out fade per segment to avoid clicks
OUT_SR = 48000
# Ceiling on the level correction for gap fills. A clean FX feed is mixed well
# below the broadcaster's commentary — 8-12dB is normal for the 2000 F1 world
# feed — so a tighter ceiling leaves every ad break audibly quieter than the
# dub around it. Still bounded, so a near-silent reference cannot make the
# fill explode into amplified noise.
FILL_GAIN_MAX = 4.0       # +12dB
# Floor on the same correction. It exists only so a freak measurement cannot
# mute a break; it must stay far enough down that a *hotter* reference can still
# be matched. A world feed mixed ~9dB above the broadcaster is normal, so the
# old 0.5 (-6dB) floor silently clipped the match and left every ad break
# audibly louder than the dub around it.
FILL_GAIN_MIN = 0.1       # -20dB
# How long each gap fill takes to rise from the level the dub left off at to its
# own matched level (and to come back down at the end). Long enough that the
# arrival reads as the sound coming back up rather than a cut, short enough that
# no race action is lost under it.
FILL_RAMP_S = 1.5
# Loudness every rendered track is normalised to (EBU R128). Both passes emit at
# this level, so the NL dub and the FX track land on the same loudness and
# switching tracks does not jump. Applied as one static gain before the AC3
# encode: no extra encode generation, and the dynamics are untouched.
TARGET_LUFS = -23.0
TRUE_PEAK_CEIL = -1.0     # never boost a track's peak above this (dBFS)
# How far the audio may sit from the picture in the finished file before a
# player, which reads forward rather than seeking, starts starving. Normal is
# well under a megabyte; the bug this catches put it a gigabyte away.
INTERLEAVE_MAX_MB = 50
# Ad detection (--drop-ads). The race is scored in cells of _CELL_S seconds.
# A cell is an ad when the dub/FX bass correlation is under _FIND (no shared
# engine rumble) AND the dub/reference frames disagree under _IMG_MAX (the
# picture is the commercial, not a quiet stretch of race). Adjacent ad cells
# merge; a break must total at least _MIN_S. Numbers from 2010 F1: real breaks
# sat at bass ~0.0 / image ~0.0, quiet racing at bass ~0.0 / image ~0.45,
# ordinary racing at bass ~0.17. The image is scored per cell, not over the
# whole low-bass stretch, so an ad embedded in a longer quiet span is not
# averaged away by the race around it.
AD_CELL_S = 15.0
AD_CORR_FIND = 0.10
AD_MIN_S = 40.0
AD_IMG_MAX = 0.20
AD_PAD_S = 3.0            # widen each break a little, for window blur at edges
AD_GROW_S = 45.0          # cap on how far edge refinement may walk from a cell
AD_REFINE_STEP = 5.0      # step size for walking a break edge to its true bound
# Fraction of the dub frame that must be the station's ad graphic (RTL's yellow
# "reclame" frame) to read as a break. Measured on 2010 F1: ad breaks ~0.24,
# racing <0.03. Only ever consulted where the bass is already low, so a yellow
# car or trackside board — which keeps its engine sound — cannot trip it.
AD_GRAPHIC_MIN = 0.08


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, **kw)


def extract_wav(src, dst, atempo=None, astream=0):
    af = ["-af", f"atempo={atempo:.8f}"] if atempo else []
    run(["ffmpeg", "-v", "error", "-y", "-i", src, "-map", f"0:a:{astream}",
         "-vn", "-ac", "1", "-ar", str(SR), *af, "-c:a", "pcm_s16le", dst])


# Each language's own name (endonym) plus every ISO 639 spelling that means
# it: 639-1 (2-letter) and the 639-2/B and 639-2/T variants where they differ.
# Files in the wild use all of them interchangeably.
LANGUAGES = [
    ("Nederlands", {"nld", "dut", "nl"}),
    ("English", {"eng", "en"}),
    ("Deutsch", {"deu", "ger", "de"}),
    ("Français", {"fra", "fre", "fr"}),
    ("Español", {"spa", "es"}),
    ("Italiano", {"ita", "it"}),
    ("Português", {"por", "pt"}),
    ("Polski", {"pol", "pl"}),
    ("Svenska", {"swe", "sv"}),
    ("Dansk", {"dan", "da"}),
    ("Norsk", {"nor", "no"}),
    ("Suomi", {"fin", "fi"}),
    ("Íslenska", {"isl", "ice", "is"}),
    ("Čeština", {"ces", "cze", "cs"}),
    ("Slovenčina", {"slk", "slo", "sk"}),
    ("Magyar", {"hun", "hu"}),
    ("Română", {"ron", "rum", "ro"}),
    ("Ελληνικά", {"ell", "gre", "el"}),
    ("Русский", {"rus", "ru"}),
    ("Türkçe", {"tur", "tr"}),
    ("العربية", {"ara", "ar"}),
    ("עברית", {"heb", "he"}),
    ("日本語", {"jpn", "ja"}),
    ("中文", {"zho", "chi", "zh"}),
    ("한국어", {"kor", "ko"}),
    ("Bahasa Indonesia", {"ind", "id"}),
    ("ไทย", {"tha", "th"}),
    ("Tiếng Việt", {"vie", "vi"}),
]


# A clean effects feed carries no speech, so zxx (no linguistic content) is
# its proper tag; sports rips in the wild also spell it 'cfx' (clean effects).
# Kept out of LANGUAGES on purpose: these codes name a role, not a language,
# so lang_title() must keep returning None for them.
FX_VARIANTS = {"zxx", "cfx"}


def lang_variants(code):
    """All spellings of a language code, so a stream tagged 'dut' is found
    when the user asked for 'nld' (and vice versa)."""
    code = (code or "").lower()
    if code in FX_VARIANTS:
        return FX_VARIANTS
    for _, group in LANGUAGES:
        if code in group:
            return group
    return {code}


def lang_title(code):
    """The language's own name, for use as a track title: nld -> Nederlands,
    eng -> English, deu -> Deutsch. None for codes we do not know (including
    zxx = no linguistic content), so no title gets written and the player
    falls back to whatever it makes of the language tag."""
    code = (code or "").lower()
    for name, group in LANGUAGES:
        if code in group:
            return name
    return None


def pick_audio_stream(path, langs):
    """Pick the audio stream tagged with the wanted language (dub files often
    also carry the original); without language tags: the first stream."""
    r = run(["ffprobe", "-v", "error", "-select_streams", "a",
             "-show_entries", "stream=index:stream_tags=language",
             "-of", "json", path])
    streams = json.loads(r.stdout).get("streams", [])
    for i, s in enumerate(streams):
        if s.get("tags", {}).get("language", "").lower() in langs:
            return i, s["tags"]["language"], len(streams)
    return 0, None, len(streams)


def pick_ref_stream(path, code):
    """Pick the reference audio stream: the one --ref-lang asks for, else the
    clean effects feed if the file carries one, else the first stream.

    Sports rips ship the world feed alongside the broadcaster's commentary,
    and it is the FX feed we want on both counts: matching, and the audio
    --fill copies into the ad breaks. Commentary there would put a second
    voice under the dub.
    """
    if code:
        return pick_audio_stream(path, lang_variants(code))
    return pick_audio_stream(path, FX_VARIANTS)


def media_duration(src):
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", src])
    return float(r.stdout.strip())


def onset_envelope_from_signal(x):
    """Onset envelope in the "music band": bass (0-250Hz) + highs (3.5-8kHz).

    Speech (~300-3000Hz) is skipped so the differing dub/original voices do
    not pollute the correlation; drums, bass and bright SFX remain.
    """
    f, _, Z = stft(x, fs=SR, nperseg=NFFT, noverlap=NFFT - HOP, padded=False)
    env = None
    for sel in (f <= 250, f >= 3500):  # normalise per band, else bass dominates
        mag = np.log1p(100 * np.abs(Z[sel]))
        flux = np.diff(mag, axis=1)
        flux[flux < 0] = 0
        e = flux.sum(axis=0)
        med = np.convolve(e, np.ones(int(FRATE * 2)) / (FRATE * 2), mode="same")
        e = e / (med + 1e-3)
        env = e if env is None else env + e
    return env.astype(np.float32)


def onset_envelope(path):
    sr, x = wavfile.read(path)
    assert sr == SR
    return onset_envelope_from_signal(x.astype(np.float32) / 32768.0)


def bass_onset_from_signal(x):
    """Onset envelope of the bass band alone (0-250Hz): engine rumble.

    For ad detection, not offset finding. A broadcaster mixes its commentary
    over the world feed's own sound, so the engine bass under a Dutch voice is
    the same rumble the clean FX feed carries — the two correlate here. A
    commercial break has none of it. The bass is what makes this clean: speech
    barely touches it, and it is the loudest thing a racing car does, so the
    match is strong while the race runs and collapses the moment it cuts away.
    """
    f, _, Z = stft(x, fs=SR, nperseg=NFFT, noverlap=NFFT - HOP, padded=False)
    mag = np.log1p(100 * np.abs(Z[f <= 250]))
    flux = np.diff(mag, axis=1)
    flux[flux < 0] = 0
    return flux.sum(axis=0).astype(np.float32)


def bass_onset(path):
    sr, x = wavfile.read(path)
    assert sr == SR
    return bass_onset_from_signal(x.astype(np.float32) / 32768.0)


def _wavsig(path):
    sr, x = wavfile.read(path)
    assert sr == SR
    return x.astype(np.float32) / 32768.0


def motion_envelope_full(path, mfps=12.5):
    """Motion envelope of the whole file, upsampled to FRATE.

    For sources where audio matching is not distinctive enough (F1: hours of
    monotonous engine noise) the video's shot cuts are the fingerprint. Both
    sources share the world feed, so the motion envelopes match exactly where
    the same picture is broadcast.
    """
    px = VW * VH
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0",
         "-vf", f"fps={mfps},scale={VW}:{VH},format=gray",
         "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    carry = b""
    prev = None
    diffs = []
    while True:
        buf = p.stdout.read(px * 2048)
        if not buf:
            break
        buf = carry + buf
        n = len(buf) // px
        carry = buf[n * px:]
        frames = np.frombuffer(buf[:n * px], dtype=np.uint8) \
            .reshape(n, VH, VW).astype(np.float32)
        if prev is not None:
            frames = np.concatenate([prev[None], frames])
        if len(frames) > 1:
            diffs.append(np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2)))
        prev = frames[-1]
    p.wait()
    env = np.concatenate(diffs) if diffs else np.zeros(1, dtype=np.float32)
    med = np.convolve(env, np.ones(int(mfps * 2)) / (mfps * 2), mode="same")
    env = (env / (med + 1e-3)).astype(np.float32)
    n_out = int(len(env) * FRATE / mfps)
    return np.interp(np.arange(n_out) * mfps / FRATE,
                     np.arange(len(env)), env).astype(np.float32)


def chain_filter(segs):
    """Enforce chronology: keep the segment chain with maximum covered time
    in which reference time keeps moving forward and the offset only ever
    moves one way.

    Replays (recaps after an ad break, post-race analysis) match genuinely
    existing material but at an "impossible" offset. Which way is impossible
    depends on which side was cut. Against a dub with its ad breaks taken out
    the offset can only grow — but when the reference is the shorter edit, as
    when a broadcast rip is matched against the complete world feed, it can
    only fall. Both chains are built and the one explaining the most material
    wins, so neither case has to be declared up front; a pair that is simply
    the same cut satisfies both and ties to rising. A small step against the
    grain (~5s) stays allowed: broadcasters sometimes rewind a little when
    resuming.
    """
    if len(segs) <= 1:
        return segs

    def en_range(s):
        return (s["track"][0][0] + s["offset"],
                s["track"][-1][0] + 8.0 + s["offset"])

    def ref_mid(s):
        """Centre of a segment in reference time. The chain is judged on
        centres, not on range endpoints: the fine tracks of neighbouring
        segments legitimately overlap at their fringes, because every plateau
        also scans the gaps around it. Demanding non-overlapping ranges threw
        away whole real segments (a series' closing act) — a replay betrays
        itself by its offset and by sitting minutes back, not by a few
        seconds of fringe overlap.
        """
        return float(np.median(s["track"][:, 0])) + s["offset"]

    w = [s["track"][-1][0] - s["track"][0][0] + 8.0 for s in segs]

    def chain(rising):
        best, prev = list(w), [-1] * len(segs)
        for i in range(len(segs)):
            for j in range(i):
                # segs are in dub-time order, so reference time must move
                # forward too, and the offset must not double back on itself
                d = segs[i]["offset"] - segs[j]["offset"]
                ok = (ref_mid(segs[i]) > ref_mid(segs[j])
                      and (d >= -5.0 if rising else d <= 5.0))
                if ok and best[j] + w[i] > best[i]:
                    best[i], prev[i] = best[j] + w[i], j
        end = int(np.argmax(best))
        keep, i = set(), end
        while i >= 0:
            keep.add(i)
            i = prev[i]
        return keep, best[end]

    keep_rise, cov_rise = chain(True)
    keep_fall, cov_fall = chain(False)
    keep = keep_rise if cov_rise >= cov_fall else keep_fall
    if cov_fall > cov_rise:
        print(f"      chronology: offsets fall — the reference is the shorter "
              f"cut ({cov_fall:.0f}s covered vs {cov_rise:.0f}s rising)")
    for i, s in enumerate(segs):
        if i not in keep:
            a, b = en_range(s)
            print(f"      chronology filter: segment REF {a:.0f}-{b:.0f}s "
                  f"(offset {s['offset']:+.1f}s) rejected — replay/recap")
    return [s for i, s in enumerate(segs) if i in keep]


def rms_track(path):
    """RMS per envelope frame — the normalised envelopes lose all energy
    information (silence is inflated into "signal"), so real silence
    detection has to come from the raw audio."""
    sr, x = wavfile.read(path)
    x = x.astype(np.float32) / 32768.0
    n = len(x) // HOP * HOP
    return np.sqrt((x[:n].reshape(-1, HOP) ** 2).mean(axis=1))


def rms_floor(rms):
    loud = rms[rms > rms.max() * 0.001]
    return 0.1 * float(np.median(loud)) if len(loud) else 1e-3


def win_rms(rms, t, dur):
    a, b = int(t * FRATE), int((t + dur) * FRATE)
    if a < 0 or b > len(rms) or b <= a:
        return 0.0
    return float(np.median(rms[a:b]))


def sliding_norm(e, L):
    c1 = np.concatenate([[0], np.cumsum(e)])
    c2 = np.concatenate([[0], np.cumsum(e * e)])
    s1 = c1[L:] - c1[:-L]
    var = (c2[L:] - c2[:-L]) - s1 * s1 / L
    var[var < 1e-9] = 1e-9
    return np.sqrt(var), s1


def offset_curve(env_nl, env_en, step_s=STEP_S):
    """Best matching reference position per dub window.

    -> rows of (t_nl, t_en, peak, margin)
    """
    L, step = int(WIN_S * FRATE), int(step_s * FRATE)
    norm_en, sum_en = sliding_norm(env_en, L)
    rows = []
    for start in range(0, len(env_nl) - L, step):
        w = env_nl[start:start + L] - env_nl[start:start + L].mean()
        nw = np.linalg.norm(w)
        if nw < 1e-6:
            continue
        w /= nw
        corr = fftconvolve(env_en, w[::-1], mode="valid")
        corr = (corr - sum_en * w.sum() / L) / norm_en
        best = int(np.argmax(corr))
        peak = float(corr[best])
        lo, hi = max(0, best - int(2 * FRATE)), best + int(2 * FRATE)
        c2 = corr.copy()
        c2[lo:hi] = -1
        rows.append((start / FRATE, best / FRATE, peak, peak - float(c2.max())))
    return np.array(rows)


COMMON_RATES = (23.976, 24.0, 25.0, 29.97, 30.0)


def stretch_env(env, f):
    """Rescale an envelope in time by factor f (analysis trick: no audio
    resampling needed to test a speed candidate)."""
    n = int(len(env) * f)
    return np.interp(np.arange(n) / f,
                     np.arange(len(env)), env).astype(np.float32)


def video_fps(path):
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", path])
    try:
        num, den = r.stdout.decode().strip().split("/")
        return float(num) / float(den)
    except (ValueError, ZeroDivisionError):
        return None


def probe_speed(env_nl, env_en, fps_nl=None, fps_en=None):
    """Generically find the speed factor that produces reliable matches.

    With a real speed difference (e.g. PAL speedup) the audio drifts so far
    within a single correlation window that NO window matches reliably — the
    regression in detect_speed then has nothing to stand on. This probe counts
    reliable windows per factor, in three layers:
      1. derived candidates: ratios of common content rates plus the fps
         ratio of this specific pair;
      2. continuous grid scan 0.84-1.20 (1% steps) as a safety net for
         non-standard factors;
      3. local refinement around the winner (0.2% steps), preferring an exact
         standard ratio nearby (masters are rarely "almost" PAL — they either
         are or they aren't).
    The regression in the main loop polishes off the remaining residual.
    """
    def count(f):
        """Score = (number of reliable windows, sum of their margins).

        The margin sum breaks ties between near-identical factors (within
        ~0.3% the same windows are reliable, but the exact factor gives
        sharper peaks).
        """
        e = stretch_env(env_nl, f) if abs(f - 1.0) > 1e-9 else env_nl
        rows = offset_curve(e, env_en, step_s=30.0)
        if not len(rows):
            return (0, 0.0)
        m = (rows[:, 3] > MARGIN_MIN) & (rows[:, 2] > PEAK_MIN)
        return (int(m.sum()), float(rows[m][:, 3].sum()))

    derived = {a / b for a in COMMON_RATES for b in COMMON_RATES}
    if fps_nl and fps_en:
        derived |= {fps_en / fps_nl, fps_nl / fps_en}
    grid = set(np.round(np.arange(0.84, 1.2001, 0.01), 6))
    cands = sorted(f for f in derived | grid | {1.0} if 0.8 <= f <= 1.25)

    counts = {}
    score = lambda f: counts[f][1]  # margin sum leads; sharper than the count
    for f in cands:
        # skip near-identical candidates (saves dozens of probes)
        if any(abs(f - g) < 5e-4 for g in counts):
            continue
        counts[f] = count(f)
    best = max(counts, key=score)

    # local refinement around the winner
    for d in (-0.004, -0.002, 0.002, 0.004):
        f = round(best * (1 + d), 6)
        if f not in counts:
            counts[f] = count(f)
    refined = max(counts, key=score)
    # an exact standard ratio nearby wins on a (near) tie
    near = [f for f in derived if abs(f / refined - 1) < 0.004]
    if near:
        for f in near:
            counts.setdefault(f, count(f))
        best_std = max(near, key=score)
        if score(best_std) >= 0.95 * score(refined):
            refined = best_std
    # only deviate from 1.0 if that convincingly yields more matches
    n1 = counts.get(1.0, (0, 0.0))[0]
    if counts[refined][0] < max(3, 2 * n1):
        refined = 1.0
    top = sorted(counts.items(), key=lambda kv: -kv[1][1])[:3]
    return refined, {round(f, 5): round(s[1], 1) for f, s in top}


def detect_speed(rows):
    """Speed factor f in t_en = o + f*t_nl, estimated within plateaus."""
    conf = rows[(rows[:, 3] > MARGIN_MIN) & (rows[:, 2] > PEAK_MIN)]
    if len(conf) < 6:
        return 1.0
    slopes, weights = [], []
    for plat in split_plateaus(conf):
        if len(plat) < 6:
            continue
        t_nl, t_en = plat[:, 0], plat[:, 1]
        f = np.polyfit(t_nl, t_en, 1)[0]
        slopes.append(f)
        weights.append(len(plat))
    if not slopes:
        return 1.0
    return float(np.average(slopes, weights=weights))


def split_plateaus(conf):
    """Group consecutive confident windows with a (near) equal offset."""
    groups, cur = [], [conf[0]]
    for row in conf[1:]:
        if abs((row[1] - row[0]) - (cur[-1][1] - cur[-1][0])) < PLATEAU_JUMP:
            cur.append(row)
        else:
            groups.append(np.array(cur))
            cur = [row]
    groups.append(np.array(cur))
    # noise: drop single-window groups with a low margin
    return [g for g in groups if len(g) >= 2 or g[0][3] > 0.3]


def local_ncc(env_nl, env_en, t_nl, offset, win_s=2.0):
    """Correlation of a short dub window against the reference at exactly
    this offset."""
    L = int(win_s * FRATE)
    a = int(t_nl * FRATE)
    b = int((t_nl + offset) * FRATE)
    if a < 0 or b < 0 or a + L > len(env_nl) or b + L > len(env_en):
        return -1.0
    w1 = env_nl[a:a + L] - env_nl[a:a + L].mean()
    w2 = env_en[b:b + L] - env_en[b:b + L].mean()
    d = np.linalg.norm(w1) * np.linalg.norm(w2)
    return float(np.dot(w1, w2) / d) if d > 1e-9 else -1.0


def local_offset(env_nl, env_en, t_nl, base_off, win_s=8.0, search_s=0.6):
    """Refined offset around base_off for one window. -> (offset, ncc) or None."""
    L = int(win_s * FRATE)
    a = int(t_nl * FRATE)
    if a < 0 or a + L > len(env_nl):
        return None
    w = env_nl[a:a + L] - env_nl[a:a + L].mean()
    nw = np.linalg.norm(w)
    if nw < 1e-6:
        return None
    w /= nw
    b0 = int((t_nl + base_off) * FRATE)
    R = int(search_s * FRATE)
    lo = max(0, b0 - R)
    seg = env_en[lo:b0 + R + L]
    if len(seg) < L + 2:
        return None
    corr = fftconvolve(seg, w[::-1], mode="valid")
    norms, sums = sliding_norm(seg, L)
    corr = (corr - sums * w.sum() / L) / norms
    k = int(np.argmax(corr))
    peak = float(corr[k])
    kf = float(k)
    if 0 < k < len(corr) - 1:  # parabolic interpolation for sub-frame precision
        y0, y1, y2 = corr[k - 1], corr[k], corr[k + 1]
        kf += 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
    return (lo + kf) / FRATE - t_nl, peak


def fine_track(env_nl, env_en, t_lo, t_hi, base_off, step_s=2.0):
    """Fine offset track within a plateau. -> array of (t_nl, offset, ncc)."""
    pts = []
    for t in np.arange(t_lo, t_hi - 6.0, step_s):
        r = local_offset(env_nl, env_en, t, base_off)
        if r and r[1] > 0.25:
            pts.append((t, r[0], r[1]))
    return np.array(pts) if pts else np.empty((0, 3))


def wmedian(vals, weights):
    order = np.argsort(vals)
    c = np.cumsum(weights[order])
    return float(vals[order][np.searchsorted(c, c[-1] / 2)])


def split_fine(track, min_step=0.04, min_support=3):
    """Recursive change-point detection on the fine track.

    Splits where the weighted median offset jumps by more than min_step and
    both sides have enough reliable points. -> list of (track, offset).
    """
    if len(track) < 2 * min_support:
        return [(track, wmedian(track[:, 1], track[:, 2]))]
    best_gain, best_i = 0.0, None
    for i in range(min_support, len(track) - min_support):
        m1 = wmedian(track[:i, 1], track[:i, 2])
        m2 = wmedian(track[i:, 1], track[i:, 2])
        # consistency requirement: points near the split must support the step
        near1 = track[max(0, i - min_support):i, 1]
        near2 = track[i:i + min_support, 1]
        if abs(np.median(near1) - m1) > min_step or abs(np.median(near2) - m2) > min_step:
            continue
        gain = abs(m2 - m1)
        if gain > best_gain:
            best_gain, best_i = gain, i
    if best_i is None or best_gain < min_step:
        return [(track, wmedian(track[:, 1], track[:, 2]))]
    return (split_fine(track[:best_i], min_step, min_support)
            + split_fine(track[best_i:], min_step, min_support))


def split_gaps(track, max_gap=12.0):
    """Split a fine track where there is no match for more than max_gap s.

    Pieces with the same offset are merged again later (bridging); this only
    prevents a segment from claiming material without evidence.
    """
    if not len(track):
        return []
    pieces, start = [], 0
    for i in range(1, len(track)):
        if track[i][0] - track[i - 1][0] > max_gap:
            pieces.append(track[start:i])
            start = i
    pieces.append(track[start:])
    return pieces


def seg_score(env_nl, env_en, track, offset):
    """Mean local correlation of a sub-track at a given offset."""
    vals = [local_ncc(env_nl, env_en, t, offset, win_s=6.0) for t in track[:, 0]]
    return float(np.mean(vals))


def merge_weak_splits(env_nl, env_en, segs):
    """Validate every split: both sides must prefer their own offset.

    Dialogue-heavy stretches produce noise splits; those are merged back here
    so no unnecessary cuts land in speech.
    """
    changed = True
    while changed:
        changed = False
        i = 0
        while i + 1 < len(segs):
            a, b = segs[i], segs[i + 1]
            if abs(a["offset"] - b["offset"]) < 0.025:
                keep = False
            else:
                keep = (seg_score(env_nl, env_en, a["track"], a["offset"])
                        > seg_score(env_nl, env_en, a["track"], b["offset"]) + 0.02
                        and seg_score(env_nl, env_en, b["track"], b["offset"])
                        > seg_score(env_nl, env_en, b["track"], a["offset"]) + 0.02)
            if keep:
                i += 1
            else:
                track = np.vstack([a["track"], b["track"]])
                segs[i] = {"offset": wmedian(track[:, 1], track[:, 2]),
                           "track": track}
                del segs[i + 1]
                changed = True
    return segs


def find_boundary(env_nl, env_en, o1, o2, t_lo, t_hi):
    """Crossover point (in dub time) where offset o1 turns into o2."""
    ts = np.arange(t_lo, t_hi, 0.1)
    if not len(ts):
        return (t_lo + t_hi) / 2
    s1 = np.array([local_ncc(env_nl, env_en, t, o1) for t in ts])
    s2 = np.array([local_ncc(env_nl, env_en, t, o2) for t in ts])
    # pick the point that explains both sides maximally
    c1 = np.concatenate([[0], np.cumsum(s1)])
    c2r = np.concatenate([[0], np.cumsum(s2[::-1])])[::-1]
    score = c1[:-1] + c2r[1:]
    return float(ts[int(np.argmax(score))])


def extend_edge(env_nl, env_en, offset, t_start, direction, t_limit):
    """Extend a plateau towards the start/end while the correlation holds.

    One weak window (e.g. pure dialogue) is allowed; two in a row is not.
    """
    t, step, misses = t_start, 0.5 * direction, 0
    good = t_start
    while True:
        nxt = t + step
        if (direction < 0 and nxt < t_limit) or (direction > 0 and nxt > t_limit):
            break
        if local_ncc(env_nl, env_en, nxt, offset, win_s=4.0) < EDGE_NCC_MIN:
            misses += 1
            if misses > 1:
                break
        else:
            misses = 0
            good = nxt
        t = nxt
    return good


VW, VH = 64, 36
CMP_ASPECT = None  # shared aspect ratio for comparisons (see main)


def has_video(path):
    r = run(["ffprobe", "-v", "error", "-select_streams", "v",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", path])
    return b"video" in r.stdout


def display_aspect(path):
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,sample_aspect_ratio",
             "-of", "csv=p=0", path])
    w, h, sar = (r.stdout.decode().strip().split(",") + ["1:1"])[:3]
    try:
        num, den = sar.split(":")
        s = float(num) / float(den) if float(den) else 1.0
    except ValueError:
        s = 1.0
    return float(w) / float(h) * (s or 1.0)


def grab_frames(path, t0, dur, fps):
    t0 = max(0.0, t0)
    vf = f"fps={fps},scale={VW}:{VH},format=gray"
    if CMP_ASPECT:
        # crop both sources to the same aspect ratio: a 4:3 center-crop master
        # next to a 16:9 master would otherwise never match
        a = f"{CMP_ASPECT:.6f}"
        vf = (f"fps={fps},crop=min(iw\\,ih*{a}):min(ih\\,iw/{a}),"
              f"scale={VW}:{VH},format=gray")
    r = run(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-i", path,
             "-t", f"{dur:.3f}", "-vf", vf, "-f", "rawvideo", "-"])
    n = len(r.stdout) // (VW * VH)
    frames = np.frombuffer(r.stdout[:n * VW * VH], dtype=np.uint8)
    return frames.reshape(n, VH, VW).astype(np.float32), t0


VFPS = 25


def frame_flat(f):
    """Is this frame (near) uniform, with nothing to compare?

    Measured with the median absolute deviation rather than the standard
    deviation: a station watermark burnt into the corner of an otherwise
    black frame lifts the std enough to pass for real content, and the
    comparison then judges watermark-versus-whatever and reports a confident
    mismatch. The MAD ignores that handful of bright pixels, so black stays
    black — and a transition to black stops vetoing perfectly good audio.
    """
    med = np.median(f)
    return float(np.median(np.abs(f - med))) < 2.0


def motion_envelope(path, t0, dur, a=1.0):
    """1D motion envelope: mean frame difference per time step.

    a = time scale of this file relative to the (atempo-corrected) analysis
    time: sampling happens at VFPS*a in file time so the envelope is uniform
    in analysis time.
    """
    frames, t0c = grab_frames(path, t0 * a, dur * a, VFPS * a)
    if len(frames) < 2 * VFPS:
        return None, t0c / a
    d = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    med = np.convolve(d, np.ones(VFPS) / VFPS, mode="same")
    return (d / (med + 1e-3)).astype(np.float32), t0c / a


def video_offset_side(en_path, nl_path, t_nl_c, offset, side, win=20.0,
                      search=1.5, nl_a=1.0):
    """Measure the offset on one side of a boundary via motion correlation.

    Cross-correlates the motion envelopes of both videos over a window of
    `win` seconds — it integrates all motion, so it is far more robust in
    quiet scenes than single-frame comparison. None = insufficient signal.
    """
    nl_t0 = t_nl_c - win - 2.0 if side < 0 else t_nl_c + 2.0
    m_nl, nl_t0c = motion_envelope(nl_path, nl_t0, win, nl_a)
    if m_nl is None:
        return None
    m_en, en_t0c = motion_envelope(en_path, nl_t0c + offset - search,
                                   win + 2 * search)
    if m_en is None or len(m_en) < len(m_nl) + 10:
        return None
    w = m_nl - m_nl.mean()
    nw = np.linalg.norm(w)
    if nw < 1e-6:
        return None
    w /= nw
    corr = fftconvolve(m_en, w[::-1], mode="valid")
    norms, sums = sliding_norm(m_en, len(w))
    corr = (corr - sums * w.sum() / len(w)) / norms
    k = int(np.argmax(corr))
    peak = float(corr[k])
    s = corr.copy()
    s[max(0, k - VFPS // 2):k + VFPS // 2] = -1  # margin outside +-0.5s
    if peak < 0.4 or (len(s) and peak - s.max() < 0.10):
        return None
    kf = float(k)
    if 0 < k < len(corr) - 1:
        y0, y1, y2 = corr[k - 1], corr[k], corr[k + 1]
        kf += 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
    return (en_t0c + kf / VFPS) - nl_t0c


def frame_vote(en_path, nl_path, t_lo, t_hi, off_own, off_alt, nl_a, n=8):
    """Head-to-head: do the frames in reference window [t_lo, t_hi] prefer
    off_own or off_alt? -> (wins_own, wins_alt, judged)

    Deliberately compares frames exactly, without the FTOL tolerance used
    elsewhere: the whole point is to resolve a difference of a few frames,
    which that tolerance would mask. Both hypotheses face the same motion, so
    the head-to-head comparison stays fair.
    """
    wins_own = wins_alt = judged = 0
    for t in np.linspace(t_lo, t_hi, n):
        en, _ = grab_frames(en_path, t, 0.05, VFPS)
        if not len(en) or frame_flat(en[0]):
            continue
        a = en[0] - en[0].mean()
        na = np.linalg.norm(a)
        scores = []
        for off in (off_own, off_alt):
            nl, _ = grab_frames(nl_path, (t - off) * nl_a, 0.05, VFPS)
            if not len(nl) or frame_flat(nl[0]):
                scores.append(None)
                continue
            b = nl[0] - nl[0].mean()
            scores.append(float((a * b).sum() / (na * np.linalg.norm(b))))
        if any(v is None for v in scores):
            continue
        judged += 1
        if scores[0] > scores[1] + 0.03:
            wins_own += 1
        elif scores[1] > scores[0] + 0.03:
            wins_alt += 1
    return wins_own, wins_alt, judged


def video_vote_step(en_path, nl_path, a, b, nl_a):
    """Fallback for when motion correlation cannot measure a step: let each
    segment's own frames choose between its offset and its neighbour's.

    Deliberately one-sided — it can only reject a jump, never confirm one,
    and only on clear evidence: a segment whose own frames would rather live
    at its neighbour's offset does not exist. A tie proves nothing here: two
    frames apart in a slow scene look identical, while the audio underneath
    may still genuinely need the shift. Absence of evidence is not evidence
    of absence, so ties keep the jump.
    -> False (phantom) or None (no verdict)
    """
    oa, ob = a["offset"], b["offset"]
    ranges = [(a["track"][0][0] + oa, a["track"][-1][0] + oa, oa, ob),
              (b["track"][0][0] + ob, b["track"][-1][0] + ob, ob, oa)]
    for lo, hi, own, alt in ranges:
        w, l, judged = frame_vote(en_path, nl_path, lo, hi, own, alt, nl_a)
        if judged >= 4 and l >= 3 and l >= 2 * w:
            return False
    return None


def video_step(en_path, nl_path, a, b, nl_a=1.0):
    """Measured offset jump across the boundary between segments a and b.

    Measures left and right separately so a constant AV-sync deviation of the
    source cancels out. None = neither window size produced a signal.
    """
    t_c = (a["track"][-1][0] + 8.0 + b["track"][0][0]) / 2
    for win in (20.0, 40.0):
        left = video_offset_side(en_path, nl_path, t_c, a["offset"], -1, win,
                                 nl_a=nl_a)
        right = video_offset_side(en_path, nl_path, t_c, b["offset"], +1, win,
                                  nl_a=nl_a)
        if left is not None and right is not None:
            return right - left
    return None


FTOL = 2  # frame tolerance: best match within +-2 frames (absorbs motion
          # combined with a sub-frame offset deviation)


def edge_profile(en_path, nl_path, t0, t1, offset, nl_a=1.0):
    """Per-frame image similarity between dub and reference at a fixed offset."""
    if t1 - t0 < 0.2:
        return [], t0
    nl, t0c = grab_frames(nl_path, t0 * nl_a, (t1 - t0) * nl_a, VFPS * nl_a)
    t0c /= nl_a
    en, _ = grab_frames(en_path, t0c + offset - FTOL / VFPS,
                        t1 - t0 + 2 * FTOL / VFPS, VFPS)
    prof = []
    for i in range(min(len(nl), max(0, len(en) - 2 * FTOL))):
        a = nl[i]
        if frame_flat(a):
            prof.append(None)  # (near) flat frame: no judgement possible
            continue
        a = a - a.mean()
        na = np.linalg.norm(a)
        best, judged = None, False
        for b in en[i:i + 2 * FTOL + 1]:
            if frame_flat(b):
                continue
            judged = True
            b = b - b.mean()
            v = float((a * b).sum() / (na * np.linalg.norm(b)))
            best = v if best is None else max(best, v)
        prof.append(best if judged else None)
    return prof, t0c


SLOT = 0.2  # resolution of the edge assignment (s)


def slot_scores(env_nl, env_en, audio_ref, en_path, nl_path, offset,
                ts, thr, nl_a):
    """Score per time slot (reference time) for the hypothesis "the dub
    matches here at this offset". Positive = evidence for (image and/or audio
    matches), negative = evidence against (image differs, audio differs).
    0 = neutral (black frame, silence): no evidence either way.
    """
    rms_nl, rms_en, floor_nl, floor_en = audio_ref
    good_thr, bad_thr = thr
    mid = (good_thr + bad_thr) / 2
    t_lo = ts[0]
    prof, t0c = edge_profile(en_path, nl_path, t_lo - offset,
                             ts[-1] + SLOT - offset, offset, nl_a)
    scores = np.zeros(len(ts))
    for k, t in enumerate(ts):
        s = 0.0
        i0 = int((t - t0c - offset) * VFPS)
        vs = [v for v in prof[max(0, i0):i0 + max(1, int(SLOT * VFPS))]
              if v is not None]
        if vs:
            v = max(vs)
            if v > good_thr:
                s += min(0.5, 2 * (v - mid))
            elif v < bad_thr:
                s -= min(0.5, 2 * (mid - v))
        t_nl = t - offset
        if (win_rms(rms_nl, t_nl - 0.75, 1.5) > floor_nl
                and win_rms(rms_en, t - 0.75, 1.5) > floor_en):
            a = local_ncc(env_nl, env_en, t_nl - 0.75, offset, win_s=1.5)
            if a > 0.35:
                s += 0.4 * min(1.0, (a - 0.35) / 0.4)
            elif a < 0.05:
                s -= 0.2
        scores[k] = s
    return scores


def silence_scores(audio_ref, ts):
    """Silence is never rewarded, only tolerated.

    Dropping dub audio needs positive evidence that it does not belong there,
    and "the reference happens to be quiet here" is not that evidence: a dub
    carries its own performance, and a localised intro can run on past the
    original's while the original sits on black. Rewarding reference silence
    threw exactly that tail away. The small constant cost instead makes the
    optimiser keep dub audio unless both neighbours score genuinely negative
    — material the reference lacks is already accounted for by the minimum
    gap at the boundary.
    """
    return np.full(len(ts), -0.02)


def quiet_cut_bonus(audio_ref, cut_ts, offset):
    """Bonus for cutting where the dub itself is quiet.

    Once the gap size is fixed by the offset jump, this is what decides where
    inside the boundary region the seam lands: a seam in a pause is
    inaudible, one mid-word is not.
    """
    rms_nl, _, floor_nl, _ = audio_ref
    return np.array([0.5 if win_rms(rms_nl, t - offset - 0.15, 0.3)
                     < 4 * floor_nl else 0.0 for t in cut_ts])


def assign_boundary(env_nl, env_en, audio_ref, en_path, nl_path, a, b,
                    thr, nl_a):
    """Optimal assignment around a boundary: A until k1, silence, B from k2.

    Picks the two cut points that maximise the total evidence score —
    symmetric and free of ordering effects. a or b may be None (outer edge:
    only one side + silence).

    A positive offset jump means the reference carries material the dub does
    not have, so the cut points must lie at least the jump apart. Any closer
    and B starts reading dub audio that A has already played: the same words
    render twice, which is plainly audible. Exactly the jump apart keeps the
    dub audio seamless across the boundary. (In dub time the rule is simply
    "the two ranges must not overlap"; the reference gap absorbs the jump.)
    """
    gap_min = max(0.0, b["offset"] - a["offset"]) if a and b else 0.0
    core_a = a["track"][-1][0] + 8.0 + a["offset"] if a else None
    core_b = b["track"][0][0] + b["offset"] if b else None
    lo = (core_a - 3.0) if a else max(0.0, b["offset"], core_b - 10.0)
    hi = (core_b + 3.0 + gap_min) if b else core_a + 10.0
    if b:
        lo = max(lo, b["offset"])  # dub time >= 0
    ts = np.arange(lo, hi, SLOT)
    m = int(np.ceil(gap_min / SLOT - 1e-9))
    if len(ts) < m + 2:
        return (a["nl_hi"] if a else None), (b["nl_lo"] if b else None)
    sil = silence_scores(audio_ref, ts)
    s_a = (slot_scores(env_nl, env_en, audio_ref, en_path, nl_path,
                       a["offset"], ts, thr, nl_a) if a else None)
    s_b = (slot_scores(env_nl, env_en, audio_ref, en_path, nl_path,
                       b["offset"], ts, thr, nl_a) if b else None)
    n = len(ts)
    # cum_a[k] = sum of A scores before k; cum_s same for silence;
    # suf_b[k] = sum of B scores from k onwards
    cum_a = np.concatenate([[0], np.cumsum(s_a)]) if a else np.zeros(n + 1)
    cum_s = np.concatenate([[0], np.cumsum(sil)])
    suf_b = (np.concatenate([np.cumsum(s_b[::-1])[::-1], [0]]) if b
             else np.zeros(n + 1))
    # maximise cum_a[k1] + (cum_s[k2]-cum_s[k1]) + suf_b[k2] over k1 <= k2-m,
    # plus a bonus for seams that land in a pause in the dub
    cut_ts = lo + np.arange(n + 1) * SLOT
    bonus_a = (quiet_cut_bonus(audio_ref, cut_ts, a["offset"]) if a
               else np.zeros(n + 1))
    bonus_b = (quiet_cut_bonus(audio_ref, cut_ts, b["offset"]) if b
               else np.zeros(n + 1))
    left = cum_a[:n + 1] - cum_s[:n + 1] + bonus_a
    best_left = np.maximum.accumulate(left)
    if m:
        shifted = np.full(n + 1, -np.inf)
        shifted[m:] = best_left[:n + 1 - m]
    else:
        shifted = best_left
    total = shifted + cum_s + suf_b + bonus_b
    k2 = int(np.argmax(total))
    k1 = int(np.argmax(left[:k2 - m + 1]))
    t1 = lo + k1 * SLOT
    t2 = lo + k2 * SLOT
    return (t1 - a["offset"] if a else None), (t2 - b["offset"] if b else None)


def calibrate_video_thr(en_path, nl_path, segs, nl_a):
    """Calibrate the image thresholds on proven-matching spots: with lower
    source quality (crop, watermark, VHS noise) the achievable NCC is lower."""
    baseline = []
    for s in sorted(segs, key=lambda s: -len(s["track"]))[:3]:
        mid = s["track"][len(s["track"]) // 2][0]
        prof, _ = edge_profile(en_path, nl_path, mid, mid + 4.0,
                               s["offset"], nl_a)
        baseline += [v for v in prof if v is not None]
    if not baseline:
        return (0.7, 0.5)
    good_thr = max(0.45, 0.75 * float(np.median(baseline)))
    print(f"      image baseline: median NCC {np.median(baseline):.2f} "
          f"-> thresholds good>{good_thr:.2f} bad<{0.65 * good_thr:.2f}")
    return (good_thr, 0.65 * good_thr)


def refine_edges(env_nl, env_en, audio_ref, en_path, nl_path, segs,
                 nl_dur, en_dur, nl_a=1.0, thr=(0.7, 0.5)):
    """Determine all segment edges via evidence optimisation (image + audio)."""
    pairs = [(None, segs[0])] + list(zip(segs, segs[1:])) + [(segs[-1], None)]
    for a, b in pairs:
        old = (a["nl_hi"] if a else None, b["nl_lo"] if b else None)
        hi_a, lo_b = assign_boundary(env_nl, env_en, audio_ref, en_path,
                                     nl_path, a, b, thr, nl_a)
        if a:
            a["nl_hi"] = min(max(hi_a, a["track"][0][0] + 2.0),
                             nl_dur, en_dur - a["offset"])
            if abs(a["nl_hi"] - old[0]) > 0.1:
                print(f"      edge refined: segment end DUB {old[0]:.2f}s "
                      f"-> {a['nl_hi']:.2f}s ({a['nl_hi'] - old[0]:+.2f}s)")
        if b:
            b["nl_lo"] = max(min(lo_b, b["track"][-1][0] + 6.0), 0.0,
                             -b["offset"])
            if abs(b["nl_lo"] - old[1]) > 0.1:
                print(f"      edge refined: segment start DUB {old[1]:.2f}s "
                      f"-> {b['nl_lo']:.2f}s ({b['nl_lo'] - old[1]:+.2f}s)")
    # Safety net, whatever the clamps above did: consecutive segments must
    # never read overlapping dub time, or that audio renders twice. Meeting
    # in the middle keeps the dub seamless and lets the reference gap absorb
    # the offset jump.
    for x, y in zip(segs, segs[1:]):
        if y["nl_lo"] < x["nl_hi"] - 1e-6:
            print(f"      boundary pulled apart: would have replayed "
                  f"{1000 * (x['nl_hi'] - y['nl_lo']):.0f}ms of dub audio")
            x["nl_hi"] = y["nl_lo"] = (x["nl_hi"] + y["nl_lo"]) / 2
    return [s for s in segs if s["nl_hi"] - s["nl_lo"] > 1.0]


def merge_pair(segs, i):
    track = np.vstack([segs[i]["track"], segs[i + 1]["track"]])
    track = track[np.argsort(track[:, 0])]
    segs[i] = {"offset": wmedian(track[:, 1], track[:, 2]), "track": track}
    del segs[i + 1]


def merge_short(segs, min_points=5):
    """Merge segments with too little evidence into the nearest neighbour.

    A claim that the offset briefly jumps and immediately jumps back needs
    solid evidence; fewer than min_points fine measurements (~10s) is almost
    always envelope noise in dialogue.
    """
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i, s in enumerate(segs):
            if len(s["track"]) >= min_points:
                continue
            cands = [j for j in (i - 1, i + 1) if 0 <= j < len(segs)]
            j = min(cands, key=lambda j: abs(segs[j]["offset"] - s["offset"]))
            merge_pair(segs, min(i, j))
            changed = True
            break
    return segs


def video_arbitrate(en_path, nl_path, segs, min_step=0.08, nl_a=1.0):
    """Have the video confirm every proposed offset jump >= min_step.

    Audio envelopes can produce phantom jumps in dialogue-heavy stretches;
    the frames do not lie (except below ~2 frames of quantisation, hence
    min_step). Jump not confirmed -> merge the segments.
    """
    i = 0
    while i + 1 < len(segs):
        step = segs[i + 1]["offset"] - segs[i]["offset"]
        if abs(step) < min_step:
            i += 1
            continue
        meas = video_step(en_path, nl_path, segs[i], segs[i + 1], nl_a)
        if meas is not None:
            reject = (abs(meas) < 0.4 * abs(step)
                      or np.sign(meas) != np.sign(step))
            tag = f"measured {meas:+.3f}s"
        else:
            # motion correlation could not measure it: fall back to a direct
            # head-to-head frame vote, which still works in quiet scenes
            reject = video_vote_step(en_path, nl_path, segs[i],
                                     segs[i + 1], nl_a) is False
            tag = "frame vote" if reject else "undecided (static) — kept"
        if reject:
            print(f"      video rejects jump {step:+.3f}s ({tag}) -> merged")
            merge_pair(segs, i)
            i = max(0, i - 1)
        else:
            print(f"      video confirms jump {step:+.3f}s ({tag})")
            i += 1
    return segs


def image_ncc_window(en_path, nl_path, ref_t, dub_t, span, nl_a, n=4):
    """Median dub/reference frame correlation over a short span (~span sec).

    Both come off the same world feed, so during the race they show the same
    shots and correlate well even under a station's graphics; over a Dutch
    ad-break window they do not, because the dub frame is the ad. A few frames
    are taken across the span and the median kept: single frames are noisy
    where the two feeds cut cameras a beat apart, so one is not enough, but a
    short span is local enough that an ad edge does not blur into the race
    beside it. -> median NCC, or None if the span held nothing to compare.
    """
    vals = []
    for k in range(n):
        t = (k + 0.5) * span / n
        ef, _ = grab_frames(en_path, ref_t + t, 0.04, VFPS)
        nf, _ = grab_frames(nl_path, (dub_t + t) * nl_a, 0.04 * nl_a, VFPS * nl_a)
        if not len(ef) or not len(nf) or frame_flat(ef[0]) or frame_flat(nf[0]):
            continue
        a, b = ef[0].ravel() - ef[0].mean(), nf[0].ravel() - nf[0].mean()
        d = np.sqrt((a * a).sum() * (b * b).sum())
        if d:
            vals.append(float((a * b).sum() / d))
    return float(np.median(vals)) if vals else None


def ad_graphic_fraction(nl_path, dub_t, span, nl_a, n=4):
    """Fraction of the dub frame taken up by a broadcaster's ad-break graphic.

    The Comskip signal: a station overlays a distinctive full-screen graphic
    during commercials, and its presence — not any correlation — is what marks
    the break. RTL's races wrap a shrunken race window in a large saturated
    yellow "reclame" frame; that yellow blankets a quarter of the picture
    through the break and is all but absent from the racing, so it catches the
    picture-in-picture ads that image correlation cannot, where the race in the
    corner keeps the frames matching. Broadcaster-specific by nature: on
    material without such a graphic it simply reads ~0 and changes nothing.
    """
    fracs = []
    for k in range(n):
        t = (dub_t + (k + 0.5) * span / n) * nl_a
        p = run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t):.3f}",
                 "-i", nl_path, "-frames:v", "1", "-vf", "scale=160:90",
                 "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
        a = np.frombuffer(p.stdout, np.uint8)
        if a.size < 160 * 90 * 3:
            continue
        rgb = a[:160 * 90 * 3].reshape(-1, 3).astype(int)
        R, G, B = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        yellow = (R > 170) & (G > 120) & (B < 90) & (np.abs(R - G) < 70)
        fracs.append(float(yellow.mean()))
    return float(np.median(fracs)) if fracs else 0.0


def detect_ads(segments, en_wav, nl_wav, en_path, nl_path, nl_a):
    """Find ad-break windows sitting inside placed dub segments.

    A broadcaster with a picture-in-picture ad break does not cut the race —
    it shrinks it into a corner and plays a commercial over the rest. The
    video still tracks (that corner is the world feed), so segmentation sees
    no jump and places the dub audio continuously; but that audio is the
    commercial. Neither the sync residual nor the continuity guard can see it,
    because nothing is misplaced — the wrong thing is in the right spot.

    Two signals, because one is not enough, and both judged at the same fine
    grain. The bass onset of the dub stops matching the FX feed's (no shared
    engine rumble) — but so does a genuinely quiet moment, a safety car with
    the pack gone, so bass alone flags real race too. The frames settle it:
    over an ad the dub picture is the commercial and does not match the
    reference, over a quiet moment it is still the race and does. A cell of the
    grid is an ad only where both agree; adjacent ad cells merge into a break.

    The grain matters. An early version confirmed with the image averaged over
    the whole bass-flagged stretch, and a real ad embedded in a longer quiet
    span washed out — half race, half commercial, mean above threshold, missed.
    Scoring the image per cell keeps the ad from hiding inside the race around
    it.

    -> list of (ref_start, ref_end) to carve out (and fill from FX).
    """
    e_ref, e_dub = bass_onset_from_signal(_wavsig(en_wav)), \
        bass_onset_from_signal(_wavsig(nl_wav))
    win = int(10 * FRATE)
    smooth = int(9)  # ~45s median, to judge a stretch not a blip
    ads = []
    for s in segments:
        off = s["offset"]
        r0, r1 = s["ref_start"], s["ref_end"]
        # bass correlation of the two envelopes at the segment's own alignment
        ts, rs = [], []
        t = r0
        while t + 10 <= r1:
            i_ref, i_dub = int(t * FRATE), int((t - off) * FRATE)
            a = e_ref[i_ref:i_ref + win]
            b = e_dub[i_dub:i_dub + win]
            if len(a) == win and len(b) == win:
                a, b = a - a.mean(), b - b.mean()
                d = np.sqrt((a * a).sum() * (b * b).sum())
                ts.append(t)
                rs.append(float((a * b).sum() / d) if d else 0.0)
            t += 5
        if len(rs) < smooth:
            continue
        rs = medfilt(np.array(rs), smooth)
        ts = np.array(ts)

        # score each cell: bass from the smoothed curve, and — only where the
        # bass is already low, a small slice of the race, so the frame grabs
        # stay cheap — the image against the reference and the ad-graphic
        # fraction in the dub. Two independent ways to see a break: it does not
        # look like the race, or it wears the station's ad graphic.
        gs, basses, imgs, yels = [], [], [], []
        g = r0
        while g + AD_CELL_S <= r1:
            bass = float(rs[min(np.searchsorted(ts, g), len(rs) - 1)])
            img, yel = None, 0.0
            if bass < AD_CORR_FIND:
                img = image_ncc_window(en_path, nl_path, g, g - off,
                                       AD_CELL_S, nl_a)
                yel = ad_graphic_fraction(nl_path, g - off, AD_CELL_S, nl_a)
            gs.append(g)
            basses.append(bass)
            imgs.append(img)
            yels.append(yel)
            g += AD_CELL_S
        # smooth the image over a few cells before judging it. A picture-in-
        # picture ad keeps a shrunken race in one corner, and that corner
        # flickers into correlation frame by frame; taken cell by cell the
        # image jumps above the line and back, splintering one break into stubs
        # too short to count. A short median rides through the flicker without
        # blending in the race beside the break, whose frames sit far higher
        # and stay there. Cells the bass never marked count as race (1.0).
        iarr = np.array([1.0 if v is None else v for v in imgs])
        if len(iarr) >= 3:
            iarr = medfilt(iarr, 3)
        cells = []
        for k, g in enumerate(gs):
            is_ad = basses[k] < AD_CORR_FIND and (
                (imgs[k] is not None and iarr[k] < AD_IMG_MAX)
                or yels[k] > AD_GRAPHIC_MIN)
            cells.append((g, is_ad, basses[k], imgs[k]))

        # bridge a lone non-ad cell between ad cells: a commercial break is one
        # stretch, and a single frame-window that happens to correlate (a cut
        # back to the race-corner, a shared logo) must not split it in two and
        # leave a few seconds of ad audio standing in the seam.
        flags = [c[1] for c in cells]
        for k in range(1, len(flags) - 1):
            if not flags[k] and cells[k - 1][1] and cells[k + 1][1]:
                flags[k] = True

        # confirm the breaks from the two-signal cells FIRST, at full length,
        # before touching the edges. A break is only a run that already clears
        # AD_MIN_S on image-backed evidence — refinement adjusts edges, it never
        # conjures a break out of a stray low cell.
        def refine(edge, step_dir):
            """Walk a break edge out (or in) to where the ad really ends.

            The 15s cells find the body but round its edges: a cell straddling
            the ad and the race scores mixed and falls the wrong side. Step in
            AD_REFINE_STEP increments while both signals still read ad — the
            bass fails to match the race AND the picture does not either — and
            stop when the race comes back. One stray step is forgiven: the ad's
            shrunken race-corner flickers into correlation for a frame or two,
            and a single high reading must not cut the walk short and strand the
            rest of the ad — only a second confirms the race is really back.
            """
            t = edge
            misses = 0
            while abs(t - edge) < AD_GROW_S:
                nt = t + step_dir * AD_REFINE_STEP
                w0 = min(t, nt)
                if w0 < r0 or w0 + AD_REFINE_STEP > r1:
                    break
                bass = float(np.interp(w0 + AD_REFINE_STEP / 2, ts, rs))
                img = image_ncc_window(en_path, nl_path, w0, w0 - off,
                                       AD_REFINE_STEP, nl_a, n=3)
                yel = ad_graphic_fraction(nl_path, w0 - off, AD_REFINE_STEP,
                                          nl_a, n=2)
                ad = bass < AD_CORR_FIND and (
                    (img is not None and img < AD_IMG_MAX)
                    or yel > AD_GRAPHIC_MIN)
                if ad:
                    t = nt
                    misses = 0
                elif misses == 0 and bass < AD_CORR_FIND:
                    t = nt          # forgive one flicker while the bass holds
                    misses += 1
                else:
                    break
            return t

        i = 0
        while i < len(cells):
            if not flags[i]:
                i += 1
                continue
            j = i
            while j < len(cells) and flags[j]:
                j += 1
            if cells[j - 1][0] + AD_CELL_S - cells[i][0] >= AD_MIN_S:
                bm = np.median([c[2] for c in cells[i:j]])
                iv = [c[3] for c in cells[i:j] if c[3] is not None]
                im = np.median(iv) if iv else float("nan")
                a_t = refine(cells[i][0], -1) - AD_PAD_S
                b_t = refine(cells[j - 1][0] + AD_CELL_S, +1) + AD_PAD_S
                ads.append((a_t, b_t))
                print(f"      ad break: REF {a_t:8.2f}s - {b_t:8.2f}s "
                      f"({b_t - a_t:5.1f}s, bass {bm:+.2f}, image {im:+.2f}) "
                      f"-> filling from reference")
            i = j
    return ads


def carve_ads(segments, ads):
    """Cut ad ranges out of the placed segments (on the reference timeline).

    What is removed becomes a reference stretch with no dub audio, so the
    normal gap machinery fills it from the FX feed. Offsets are unchanged: an
    ad window does not move the race, it overlays it.
    """
    out = []
    for s in segments:
        pieces = [(s["ref_start"], s["ref_end"])]
        for a, b in ads:
            nxt = []
            for lo, hi in pieces:
                if b <= lo or a >= hi:      # no overlap
                    nxt.append((lo, hi))
                    continue
                if a > lo:
                    nxt.append((lo, a))
                if b < hi:
                    nxt.append((b, hi))
            pieces = nxt
        for lo, hi in pieces:
            if hi - lo >= 0.5:
                out.append({**s, "ref_start": lo, "ref_end": hi})
    return out


def empty_streams(path, kind):
    """Indices of streams of this kind that carry no packets at all.

    A rip's subtitle track is sometimes an empty stub: declared in the header,
    never a single cue. Copying one along poisons the mux — see mux_output.
    """
    r = run(["ffprobe", "-v", "error", "-select_streams", kind,
             "-count_packets", "-show_entries", "stream=nb_read_packets",
             "-of", "csv=p=0", path])
    counts = [c for c in r.stdout.decode().split() if c.strip()]
    return [i for i, c in enumerate(counts) if c.strip(",") in ("0", "N/A")]


def interleave_check(path, at=None):
    """How far the audio sits from the video in the file, in bytes.

    A player reads forward and keeps a small window in memory, so audio must
    be written next to the picture it belongs to. Nothing in the sync maths
    can tell whether that happened; this reads the finished file back.
    """
    dur = media_duration(path)
    at = at if at is not None else dur / 2

    def pos(stream):
        r = run(["ffprobe", "-v", "error", "-select_streams", stream,
                 "-show_entries", "packet=pos", "-of", "csv=p=0",
                 "-read_intervals", f"{at:.0f}%+0.5", path])
        vals = [int(v) for v in r.stdout.decode().split()
                if v.strip().strip(",").isdigit()]
        return vals[0] if vals else None

    v = pos("v:0")
    if v is None:
        return []
    n = len(json.loads(run(["ffprobe", "-v", "error", "-select_streams", "a",
                            "-show_entries", "stream=index", "-of", "json",
                            path]).stdout).get("streams", []))
    out = []
    for i in range(n):
        p = pos(f"a:{i}")
        out.append(abs(p - v) if p is not None else None)
    return out


def mux_output(en_path, ac3_path, out_path, nl_lang, nl_title=None,
               en_title=None, en_lang=None, dub_first=False, en_astream=0):
    """Mux the reference source + synced dub audio into a single MKV.

    All original streams (video, audio, subtitles, attachments) are copied;
    the dub is added as an extra audio stream. Titles/languages are
    configurable, e.g. dub "RTL4 (Olav Mol - Allard Kalff)" / nld and
    reference "FX" / zxx (no linguistic content) for a clean sports feed.

    Without a title only the language tag is written; the player then decides
    what to show.

    Two guards around ffmpeg's interleaving. It writes a packet once every
    stream has one queued, or once the queue spans max_interleave_delta (10s
    by default) — and that second escape hatch is the problem: a stream that
    delivers nothing keeps tripping it, and the dub ends up written in one
    lump at the end of the file, far from the picture. It measures and plays
    fine under ffmpeg, which seeks at will, and stutters or falls silent in a
    real player, which does not. Rips carry such streams: a 2010 F1 source had
    a subtitle track holding one cue, at 6855s of 6878s.

    So the hatch is closed, which is what makes the interleaving correct, and
    streams with no packets at all are dropped instead of copied. Note what
    that does and does not buy: closing the hatch makes ffmpeg buffer until
    every stream has delivered, so peak memory follows the largest gap in the
    sparsest stream — for that 2010 source, near enough the whole file (3.4GB
    for a 2.5GB mux). Dropping empty streams removes the worst of it, but a
    stream that is merely sparse still costs. interleave_check() reads the
    result back either way, since neither guard proves the file is right.
    """
    r = run(["ffprobe", "-v", "error", "-show_entries",
             "stream=index,codec_type:stream_tags=language,title",
             "-of", "json", en_path])
    streams = json.loads(r.stdout)["streams"]
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    n_audio = len(audio)
    # dub_first puts the dub in front and makes it the default track, for
    # collections watched primarily in the dub language
    a_maps = (["-map", "1:a", "-map", "0:a"] if dub_first
              else ["-map", "0:a", "-map", "1:a"])
    # --ref-title/--ref-lang describe the stream dubtail actually used, which
    # is not always the first one: a sports reference carries commentary next
    # to the FX feed. All reference streams are copied in order, so the dub
    # sits after them (or first, with dub_first shifting the rest up by one).
    dub_i = 0 if dub_first else n_audio
    ref_i = en_astream + 1 if dub_first else en_astream
    n_subs = len([s for s in streams if s.get("codec_type") == "subtitle"])
    drop = set(empty_streams(en_path, "s")) if n_subs else set()
    if drop:
        print(f"      dropping {len(drop)} empty subtitle stream(s) — a stream "
              f"without packets breaks the mux's interleaving")
    s_maps = []
    for i in range(n_subs):
        if i not in drop:
            s_maps += ["-map", f"0:s:{i}"]
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", en_path, "-i", ac3_path,
           "-map", "0:v", *a_maps, *s_maps, "-map", "0:t?",
           "-c", "copy", "-max_interleave_delta", "0"]
    if en_lang:
        cmd += [f"-metadata:s:a:{ref_i}", f"language={en_lang}"]
    elif (en_astream < len(audio) and audio[en_astream].get("tags", {})
          .get("language", "und") in ("", "und")):
        cmd += [f"-metadata:s:a:{ref_i}", "language=eng"]  # assume EN reference
    if en_title:
        cmd += [f"-metadata:s:a:{ref_i}", f"title={en_title}"]
    cmd += [f"-metadata:s:a:{dub_i}", f"language={nl_lang}"]
    if nl_title:
        cmd += [f"-metadata:s:a:{dub_i}", f"title={nl_title}"]
    for i in range(n_audio + 1):
        want = "default" if i == (dub_i if dub_first else ref_i) else "0"
        cmd += [f"-disposition:a:{i}", want]
    cmd += [out_path]
    run(cmd)


def decode_full(src, atempo=None, astream=0, channels=None):
    """Full-quality audio as float32 (samples, channels) @ 48kHz."""
    if channels is None:
        r = run(["ffprobe", "-v", "error", "-select_streams", f"a:{astream}",
                 "-show_entries", "stream=channels", "-of", "csv=p=0", src])
        channels = int(r.stdout.decode().strip().strip(",").split(",")[0] or 2)
    af = ["-af", f"atempo={atempo:.8f}"] if atempo else []
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", src,
                        "-map", f"0:a:{astream}", "-vn", "-ac", str(channels),
                        "-ar", str(OUT_SR), *af, "-f", "f32le", "-"],
                       check=True, capture_output=True)
    x = np.frombuffer(p.stdout, dtype=np.float32)
    return x.reshape(-1, channels), channels


def snap_to_joins(segments, joins_path, nl_a, tol=3.0, min_gap=30.0):
    """Put every segment edge that borders a removed ad break exactly on the
    seam where the dub file was cut.

    Matching cannot find these edges accurately — it locates them from picture
    motion and lands 0.05-1.5s off. Late by a third of a second is already
    audible: the first syllable of the commentator's "welkom terug" plays into
    the gap before the fill takes over, and early clips the last word he said
    going in. But the seams are not something to estimate — whoever cut the ads
    knows them exactly (reclamevrij writes them next to its output), so an edge
    within `tol` of a known seam is moved onto it.

    Edits `segments` in place; returns how many edges moved.
    """
    with open(joins_path) as f:
        joins = json.load(f)["joins"]
    if not joins:
        return 0

    def nearest(t):
        j = min(joins, key=lambda x: abs(x - t))
        return j if abs(j - t) <= tol else None

    moved = 0
    for i, s in enumerate(segments):
        nxt = segments[i + 1] if i + 1 < len(segments) else None
        # only edges that actually border a break (or the tail of the file)
        if nxt is not None and nxt["ref_start"] - s["ref_end"] < min_gap:
            continue
        j = nearest((s["ref_end"] - s["offset"]) * nl_a)
        if j is not None:
            s["ref_end"] = j / nl_a + s["offset"]
            moved += 1
        if nxt is not None:
            j2 = nearest((nxt["ref_start"] - nxt["offset"]) * nl_a)
            if j2 is not None:
                nxt["ref_start"] = j2 / nl_a + nxt["offset"]
                moved += 1
    return moved


def measure_loudness(path, in_args):
    """(integrated LUFS, sample peak dBFS) of an audio file, via ffmpeg's EBU
    R128 meter. `in_args` are the input options describing a raw stream.
    Returns (None, None) when the meter says nothing usable (near-silence)."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *in_args,
                        "-i", path, "-af", "ebur128=peak=true", "-f", "null",
                        "-"], capture_output=True, text=True)
    lufs = re.findall(r"\bI:\s+(-?[\d.]+) LUFS", r.stderr)
    peak = re.findall(r"\bPeak:\s+(-?[\d.]+) dBFS", r.stderr)
    return (float(lufs[-1]) if lufs else None,
            float(peak[-1]) if peak else None)


def normalise_gain(path, in_args, target):
    """dB of static gain that puts `path` at `target` LUFS, held back so the
    peak never crosses TRUE_PEAK_CEIL (attenuation is never held back — only a
    boost can clip). Returns (gain_db, measured_lufs)."""
    lufs, peak = measure_loudness(path, in_args)
    if lufs is None or lufs < -70:          # silent/unmeasurable: leave it alone
        return 0.0, lufs
    gain = target - lufs
    if peak is not None and gain > 0:
        gain = min(gain, max(0.0, TRUE_PEAK_CEIL - peak))
    return gain, lufs


def _level(x, blk=0.4):
    """Level of a mono stretch: the median of its short-block RMS. The median is
    what lets speech and continuous engine noise be compared — a plain RMS is
    dragged down by the pauses between sentences and up by the loudest peaks,
    so matching on it leaves the (gapless) fill sounding louder than the dub."""
    if x.size == 0:
        return 0.0
    n = int(blk * OUT_SR)
    if x.size < n:
        return float(np.sqrt((x ** 2).mean() + 1e-18))
    m = x.size // n
    r = np.sqrt((x[:m * n].reshape(m, n) ** 2).mean(axis=1) + 1e-18)
    return float(np.median(r))


def fill_gaps(out_audio, en_audio, en_silent):
    """Fill stretches without dub audio using the original reference audio.

    Two things must line up or the break is plainly audible, and each needs its
    own fix:

    *Level* is matched per gap. One global ratio cannot serve a world feed that
    runs hotter than the broadcaster at one break and quieter at the next (on a
    2011 race both happen, ±5dB either way), so every gap gets the ratio between
    the reference inside it and the dub on both sides of it.

    *Edges* are ramped. The broadcaster fades its own audio out before going to
    commercial, so the cut deliberately lands on that near-silent moment — and a
    fill that starts at full level right there slams in up to 12dB above what
    just played. Each fill therefore enters at the level the dub actually left
    off at and rises to the matched level over FILL_RAMP_S, then mirrors that on
    the way out to meet the returning commentary.
    """
    n = min(len(out_audio), len(en_audio))
    o_m, e_m = out_audio[:n].mean(axis=1), en_audio[:n].mean(axis=1)
    fade = int(FADE_S * OUT_SR)
    edge = int(0.35 * OUT_SR)       # window that samples the dub at the seam
    near = int(20.0 * OUT_SR)       # how much dub around the gap sets the level
    skip = int(1.0 * OUT_SR)        # ...skipping the broadcaster's own fade
    gains = []
    for a, b in en_silent:
        i0, i1 = int(a * OUT_SR), min(int(b * OUT_SR), n)
        if i1 - i0 < fade:
            continue
        fx = _level(e_m[i0:i1])
        if fx <= 0:
            continue
        # the dub's level on either side, past its fade-down/up at the seam
        nl_ctx = np.concatenate([o_m[max(0, i0 - skip - near):max(0, i0 - skip)],
                                 o_m[min(n, i1 + skip):min(n, i1 + skip + near)]])
        nl = _level(nl_ctx)
        gain = float(np.clip((nl / fx) if nl > 0 else 1.0,
                             FILL_GAIN_MIN, FILL_GAIN_MAX))
        # where the dub actually is at the seam, so the fill can start there
        g_in = float(np.clip(_level(o_m[max(0, i0 - edge):i0]) / fx,
                             FILL_GAIN_MIN * 0.2, gain))
        g_out = float(np.clip(_level(o_m[i1:min(n, i1 + edge)]) / fx,
                              FILL_GAIN_MIN * 0.2, gain))

        chunk = en_audio[i0:i1] * gain
        ramp = min(int(FILL_RAMP_S * OUT_SR), (i1 - i0) // 3)
        if ramp > 1:
            # interpolate the ramp in dB: a linear amplitude slope still reads
            # as a sudden arrival at the top end
            up = np.logspace(np.log10(g_in / gain), 0.0, ramp)
            chunk[:ramp] *= up[:, None]
            chunk[-ramp:] *= np.logspace(0.0, np.log10(g_out / gain),
                                         ramp)[:, None]
        k = min(fade, (i1 - i0) // 2)          # click guard at the hard seam
        chunk[:k] *= np.linspace(0, 1, k)[:, None]
        chunk[-k:] *= np.linspace(1, 0, k)[:, None]
        out_audio[i0:i1] = chunk
        gains.append(gain)
    return gains


def render(segments, nl_audio, en_dur):
    """Place the dub audio per segment onto the reference timeline."""
    out = np.zeros((int(en_dur * OUT_SR), nl_audio.shape[1]), dtype=np.float32)
    fade = int(FADE_S * OUT_SR)
    for seg in segments:
        e0, e1, off = seg["ref_start"], seg["ref_end"], seg["offset"]
        n0 = int(round((e0 - off) * OUT_SR))
        d0 = int(round(e0 * OUT_SR))
        n = min(int(round((e1 - e0) * OUT_SR)), len(nl_audio) - n0, len(out) - d0)
        if n0 < 0:
            d0 -= n0
            n += n0
            n0 = 0
        if n <= 0:
            continue
        chunk = nl_audio[n0:n0 + n].copy()
        k = min(fade, n // 2)
        chunk[:k] *= np.linspace(0, 1, k)[:, None]
        chunk[-k:] *= np.linspace(1, 0, k)[:, None]
        out[d0:d0 + n] = chunk
    return out


def enforce_dub_continuity(segments):
    """Last guard on the finished plan: consecutive segments must not read
    overlapping dub time, or that audio is rendered — and heard — twice.

    This deliberately runs on `segments`, the plan render() actually uses,
    rather than on the working edges: the per-segment AV-sync refinement
    shifts each offset independently and can silently re-open an overlap that
    was closed earlier. Meeting in the middle keeps the dub seamless and lets
    the reference gap absorb the difference.

    Worth having even though the boundary optimiser already forbids overlap:
    this failure is inaudible to the verification pass (which only checks
    whether audio sits at the right place, not whether it occurs twice), so
    without a guard it can only be caught by ear.
    """
    fixed = []
    for x, y in zip(segments, segments[1:]):
        x_end = x["ref_end"] - x["offset"]        # in dub time
        y_start = y["ref_start"] - y["offset"]
        if y_start < x_end - 0.02:
            overlap = x_end - y_start
            mid = (x_end + y_start) / 2
            x["ref_end"] = mid + x["offset"]
            y["ref_start"] = mid + y["offset"]
            fixed.append(round(overlap, 3))
            print(f"      guard: boundary pulled apart — {1000 * overlap:.0f}ms "
                  f"of dub audio would have played twice")
    return fixed


def verify(out_audio, env_en, skip_ranges=None):
    """Residual offsets of the rendered track against the reference (~0 expected).

    Windows inside skip_ranges (stretches filled with --fill: copied reference
    audio that matches perfectly by definition) do not count.
    """
    mono = out_audio.mean(axis=1)
    mono16 = resample_poly(mono, SR, OUT_SR).astype(np.float32)
    tmp_env = onset_envelope_from_signal(mono16)
    rows = offset_curve(tmp_env, env_en)
    conf = rows[(rows[:, 3] > MARGIN_MIN) & (rows[:, 2] > PEAK_MIN)]
    if skip_ranges is not None and len(conf):
        mid = conf[:, 0] + WIN_S / 2
        keep = np.ones(len(conf), dtype=bool)
        for a, b in skip_ranges:
            keep &= ~((mid > a) & (mid < b))
        conf = conf[keep]
    res = conf[:, 1] - conf[:, 0]
    return conf, res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dub", help="dub file (the audio to be synced)")
    ap.add_argument("ref", help="reference file (video that stays intact)")
    ap.add_argument("-o", "--output", default=None,
                    help="output: .mkv (reference + dub track muxed, default) "
                         "or .ac3 (only the synced dub track)")
    ap.add_argument("-b", "--bitrate", default="384k")
    ap.add_argument("--target-lufs", default=str(TARGET_LUFS), metavar="LUFS",
                    help=f"normalise the rendered track to this integrated "
                         f"loudness (default {TARGET_LUFS}, EBU R128) so every "
                         f"pass emits at the same level; 'none' to leave the "
                         f"level untouched")
    ap.add_argument("--report", default=None, help="path for the JSON report")
    ap.add_argument("--match", choices=("audio", "video"), default="audio",
                    help="matching signal: 'audio' (onset envelopes; series/"
                         "films) or 'video' (motion envelopes; sports/races "
                         "where the audio is too monotonous and both sources "
                         "share the same world feed)")
    ap.add_argument("--fill", action="store_true",
                    help="fill stretches without dub audio (bumpers, "
                         "eyecatchers, outro) with the original audio from "
                         "the reference file, at a matching volume")
    ap.add_argument("--dub-title", "--nl-title", default=None,
                    help='track name for the dub stream, e.g. '
                         '"RTL4 (Olav Mol - Allard Kalff)". Default: the '
                         "language's own name (nld -> Nederlands)")
    ap.add_argument("--dub-lang", "--nl-lang", default="nld",
                    help="language code for the dub stream (ISO 639-2); also "
                         "picks the dub stream from a multi-track file and "
                         "names the output, default nld")
    ap.add_argument("--ref-title", "--en-title", default=None,
                    help='track name for the reference audio stream, e.g. "FX"')
    ap.add_argument("--ref-lang", "--en-lang", default=None,
                    help="language code for the reference stream, e.g. zxx "
                         "(no linguistic content) for a clean FX feed")
    ap.add_argument("--dub-default", action="store_true",
                    help="put the dub track first and mark it default in the "
                         "muxed MKV (for collections watched in the dub "
                         "language)")
    ap.add_argument("--dub-track", "--nl-track", type=int, default=None,
                    help="audio stream index (0-based) of the dub inside the "
                         "dub file; default: the stream tagged nld/dut, "
                         "otherwise the first one")
    ap.add_argument("--ref-track", "--en-track", type=int, default=None,
                    help="audio stream index (0-based) of the reference audio "
                         "inside the reference file; default: the stream "
                         "tagged --ref-lang, else a clean effects feed "
                         "(zxx/cfx), else the first one")
    ap.add_argument("--speed", type=float, default=None,
                    help="force the speed factor (t_ref = offset + speed * "
                         "t_dub), e.g. 1.042709 for PAL speedup; "
                         "default: detect automatically")
    ap.add_argument("--drop-ads", action="store_true",
                    help="detect picture-in-picture ad breaks (the race shrinks "
                         "into a corner while a commercial plays) and fill them "
                         "from the reference instead of placing the dub's ad "
                         "audio; needs --fill and a reference with real audio")
    ap.add_argument("--snap-joins", metavar="JSON",
                    help="put segment edges that border a removed ad break "
                         "exactly on the seams listed in this file (written by "
                         "reclamevrij as <output>.joins.json). Matching alone "
                         "lands them up to 1.5s off, which leaks the return "
                         "greeting into the gap or clips the last word")
    ap.add_argument("--segments-from", metavar="REPORT",
                    help="skip the alignment analysis and place the dub "
                         "per the segments of this (hand-edited, e.g. "
                         "via qcplay) report JSON; renders, fills and "
                         "muxes as usual")
    args = ap.parse_args()
    args.target_lufs = (None if str(args.target_lufs).lower() in ("none", "off")
                        else float(args.target_lufs))

    dub_lang = args.dub_lang.lower()
    dub_title = args.dub_title or lang_title(dub_lang)
    out = (args.output
           or os.path.splitext(args.ref)[0] + f".{dub_lang}-sync.mkv")
    do_mux = not out.lower().endswith(".ac3")
    tmp = tempfile.mkdtemp(prefix="dubtail-")
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)  # never leak temp
    nl_wav, en_wav = os.path.join(tmp, "nl.wav"), os.path.join(tmp, "en.wav")
    ac3_out = os.path.join(tmp, "dub-sync.ac3") if do_mux else out

    print("[1/6] extracting audio...")
    if args.dub_track is not None:
        nl_astream = args.dub_track
    else:
        variants = lang_variants(dub_lang)
        nl_astream, lang, n_streams = pick_audio_stream(args.dub, variants)
        if n_streams > 1:
            print(f"      dub file has {n_streams} audio streams -> "
                  f"stream {nl_astream}"
                  + (f" (language={lang})" if lang else
                     f" (no {dub_lang} tag found)"))
    if not args.segments_from:
        extract_wav(args.dub, nl_wav, astream=nl_astream)
    if args.ref_track is not None:
        en_astream = args.ref_track
    else:
        en_astream, rlang, rn_streams = pick_ref_stream(args.ref, args.ref_lang)
        if rn_streams > 1:
            print(f"      reference file has {rn_streams} audio streams -> "
                  f"stream {en_astream}"
                  + (f" (language={rlang})" if rlang else
                     " (no FX feed tagged, using the first)"))
    extract_wav(args.ref, en_wav, astream=en_astream)
    en_dur = media_duration(args.ref)

    if args.segments_from:
        # QC found a mis-placed cut: qcplay writes a corrected report, this
        # re-renders it verbatim — no analysis, same render/fill/mux/verify.
        print(f"[2/6] segments from {os.path.basename(args.segments_from)} "
              f"(skipping alignment)...")
        with open(args.segments_from) as f:
            rep = json.load(f)
        atempo = rep.get("atempo_applied")
        speed = rep.get("speed_factor") or 1.0
        segments = sorted(({"ref_start": float(s["ref_start"]),
                            "ref_end": float(s["ref_end"]),
                            "offset": float(s["offset"])}
                           for s in rep["segments"]
                           if s["ref_end"] > s["ref_start"]),
                          key=lambda s: s["ref_start"])
        if not segments:
            sys.exit(f"no segments in {args.segments_from}")
        nl_dur = media_duration(args.dub) / (atempo or 1.0)
        aud_en = onset_envelope(en_wav)
        ad_breaks = rep.get("ad_breaks") or []
        print(f"      {len(segments)} segment(s), atempo={atempo or 'none'}")
    else:
        print("[2/6] computing offset curve...")
        aud_nl, aud_en = onset_envelope(nl_wav), onset_envelope(en_wav)
        if args.match == "video":
            print("      matching on video (motion envelopes)...")
            env_nl0 = motion_envelope_full(args.dub)
            env_nl, env_en = env_nl0, motion_envelope_full(args.ref)
        else:
            env_nl, env_en = aud_nl, aud_en
        rows = offset_curve(env_nl, env_en)

        # speed correction, iterative: first the coarse factor (forced via
        # --speed, or probe: fps ratios + grid scan), then residual drift via
        # regression; t_en = o + f*t_nl -> atempo *= 1/f
        atempo, speed = None, 1.0
        forced = args.speed
        for _ in range(3):
            n_conf = int(((rows[:, 3] > MARGIN_MIN)
                          & (rows[:, 2] > PEAK_MIN)).sum()) if len(rows) else 0
            if forced is not None:
                f, how, forced = forced, "forced via --speed", None
            elif n_conf >= 6:
                f = detect_speed(rows)
                how = "regression"
            else:
                f, counts = probe_speed(env_nl, env_en,
                                        video_fps(args.dub), video_fps(args.ref))
                how = f"probe, top-3 {counts}"
            if abs(f - 1.0) <= SPEED_TOL:
                break
            speed *= f
            atempo = 1.0 / speed
            print(f"[3/6] speed difference {100 * (f - 1):+.3f}% ({how}) "
                  f"-> atempo={atempo:.6f}, re-analysing...")
            extract_wav(args.dub, nl_wav, atempo=atempo, astream=nl_astream)
            aud_nl = onset_envelope(nl_wav)
            env_nl = (stretch_env(env_nl0, 1.0 / atempo)
                      if args.match == "video" else aud_nl)
            rows = offset_curve(env_nl, env_en)
        if atempo is None:
            print(f"[3/6] no speed difference (deviation {100 * (speed - 1):+.4f}%)")

        conf = rows[(rows[:, 3] > MARGIN_MIN) & (rows[:, 2] > PEAK_MIN)]
        if len(conf) < 3:
            sys.exit("too few reliable matches — are these the same episodes?")
        plateaus = split_plateaus(conf)
        print(f"[4/6] {len(plateaus)} coarse segment(s), fine analysis on micro-cuts...")

        nl_dur = len(env_nl) / FRATE
        segs = []
        exts = [(p[0][0], p[-1][0] + WIN_S) for p in plateaus]
        for i, plat in enumerate(plateaus):
            base = wmedian(plat[:, 1] - plat[:, 0], plat[:, 3])
            # also scan the gaps before and after this plateau at the same offset:
            # speech-only stretches (intro voice-over!) miss the coarse threshold
            # but often do match on the fine pass
            t_lo = exts[i - 1][1] if i else 0.0
            t_hi = exts[i + 1][0] if i + 1 < len(plateaus) else nl_dur
            track = fine_track(env_nl, env_en, max(0.0, t_lo), t_hi, base)
            for piece in split_gaps(track):
                if len(piece) >= 3:
                    segs.extend({"offset": off, "track": sub}
                                for sub, off in split_fine(piece))
        segs.sort(key=lambda s: s["track"][0][0])
        segs = merge_weak_splits(env_nl, env_en, segs)
        segs = merge_short(segs)
        segs = chain_filter(segs)
        nl_a = atempo or 1.0  # dub file time = analysis time * nl_a
        video_ok = has_video(args.dub) and has_video(args.ref)
        if video_ok:
            global CMP_ASPECT
            aspects = (display_aspect(args.dub), display_aspect(args.ref))
            if abs(aspects[0] - aspects[1]) > 0.05:
                CMP_ASPECT = min(aspects)
                print(f"      aspect ratios {aspects[0]:.2f} vs {aspects[1]:.2f} "
                      f"-> comparing at {CMP_ASPECT:.2f} (center-crop)")
            segs = video_arbitrate(args.ref, args.dub, segs, nl_a=nl_a)
            segs = merge_weak_splits(env_nl, env_en, segs)
        for s in segs:
            s["nl_lo"], s["nl_hi"] = s["track"][0][0], s["track"][-1][0] + 8.0

        # extend the outer edges while the audio genuinely matches
        for i, s in enumerate(segs):
            off = s["offset"]
            prev_hi = segs[i - 1]["nl_hi"] if i else 0.0
            s["nl_lo"] = extend_edge(env_nl, env_en, off, s["nl_lo"], -1,
                                     max(prev_hi, -off))
            nxt_lo = segs[i + 1]["nl_lo"] if i + 1 < len(segs) else nl_dur
            s["nl_hi"] = min(extend_edge(env_nl, env_en, off, s["nl_hi"] - 4.0, +1,
                                         min(nxt_lo, nl_dur, en_dur - off) - 4.0) + 4.0,
                             nl_dur, en_dur - off)

        if not segs:
            sys.exit("no usable segments found — are these the same episodes?")

        # cut points between consecutive segments
        for a, b in zip(segs, segs[1:]):
            t_c = find_boundary(env_nl, env_en, a["offset"], b["offset"],
                                a["nl_hi"] - 4.0, b["nl_lo"] + 4.0)
            a["nl_hi"], b["nl_lo"] = t_c, t_c

        if video_ok:
            rms_nl, rms_en = rms_track(nl_wav), rms_track(en_wav)
            audio_ref = (rms_nl, rms_en, rms_floor(rms_nl), rms_floor(rms_en))
            thr = calibrate_video_thr(args.ref, args.dub, segs, nl_a)
            segs = refine_edges(aud_nl, aud_en, audio_ref, args.ref, args.dub,
                                segs, nl_dur, en_dur, nl_a, thr)

        if args.match == "video":
            # video determines the boundaries, but the dub source may have its own
            # AV sync: refine per segment the offset at which the AUDIO matches
            print("      refining audio offset per segment (source AV sync)...")
            deltas = []
            for s in segs:
                pts = [r for t in np.arange(s["nl_lo"], s["nl_hi"] - 8.0, 2.0)
                       if (r := local_offset(aud_nl, aud_en, t, s["offset"],
                                             search_s=0.8)) and r[1] > 0.25]
                if len(pts) >= 5:
                    arr = np.array(pts)
                    d = wmedian(arr[:, 0], arr[:, 1]) - s["offset"]
                    if abs(d) <= 0.7:
                        s["audio_offset"] = s["offset"] + d
                        deltas.append(d)
            med = float(np.median(deltas)) if deltas else 0.0
            print(f"      AV-sync delta: median {1000 * med:+.0f}ms "
                  f"({len(deltas)}/{len(segs)} segments measured)")
            for s in segs:
                s.setdefault("audio_offset", s["offset"] + med)

        segments = [{"ref_start": s["nl_lo"] + s["offset"],
                     "ref_end": s["nl_hi"] + s["offset"],
                     "offset": s.get("audio_offset", s["offset"])} for s in segs]

        ad_breaks = []
        if args.drop_ads:
            if not args.fill:
                print("      --drop-ads needs --fill to cover the breaks — skipping")
            else:
                print("      scanning for picture-in-picture ad breaks...")
                ad_breaks = detect_ads(segments, en_wav, nl_wav, args.ref, args.dub,
                                       nl_a)
                if ad_breaks:
                    segments = carve_ads(segments, ad_breaks)

    overlaps_fixed = enforce_dub_continuity(segments)

    if args.snap_joins:
        n_snap = snap_to_joins(segments, args.snap_joins, nl_a)
        print(f"      snapped {n_snap} segment edge(s) to the known cut seams")

    print("      segment overview (reference timeline):")
    for i, s in enumerate(segments, 1):
        print(f"        {i}: {s['ref_start']:8.2f}s - {s['ref_end']:8.2f}s  "
              f"offset {s['offset']:+8.3f}s")

    def gaps(ranges, total, min_gap=0.5):
        edges = [(0.0, ranges[0][0])]
        edges += [(a[1], b[0]) for a, b in zip(ranges, ranges[1:])]
        edges.append((ranges[-1][1], total))
        return [(a, b) for a, b in edges if b - a >= min_gap]

    nl_dropped = gaps([(s["ref_start"] - s["offset"], s["ref_end"] - s["offset"])
                       for s in segments], nl_dur)
    en_silent = gaps([(s["ref_start"], s["ref_end"]) for s in segments], en_dur)
    if nl_dropped:
        print("      dropped dub material (no match in reference — "
              "bumpers/leaders):")
        for a, b in nl_dropped:
            print(f"        DUB {a:8.2f}s - {b:8.2f}s  ({b - a:5.1f}s)")
    if en_silent:
        print("      reference without dub audio (silence on the dub track):")
        for a, b in en_silent:
            print(f"        REF {a:8.2f}s - {b:8.2f}s  ({b - a:5.1f}s)")

    print("[5/6] rendering dub audio and encoding AC3...")
    nl_audio, ch = decode_full(args.dub, atempo=atempo, astream=nl_astream)
    out_audio = render(segments, nl_audio, en_dur)
    del nl_audio  # 2h+ races: ~3GB per track, make room for the reference decode
    fill_gain = None
    if args.fill and en_silent:
        en_audio, _ = decode_full(args.ref, astream=en_astream, channels=ch)
        fill_gains = fill_gaps(out_audio, en_audio, en_silent)
        total = sum(b - a for a, b in en_silent)
        if fill_gains:
            g = 20 * np.log10(np.array(fill_gains))
            fill_gain = float(np.median(fill_gains))
            print(f"      filled {len(fill_gains)} gap(s) ({total:.1f}s) with "
                  f"original audio (per-gap gain {g.min():+.1f}..{g.max():+.1f} "
                  f"dB, ramped {FILL_RAMP_S}s at each edge)")
    raw = os.path.join(tmp, "out.f32")
    out_audio.tofile(raw)
    raw_args = ["-f", "f32le", "-ar", str(OUT_SR),
                "-ch_layout", "stereo" if ch == 2 else f"{ch}c"]
    # Level every rendered track to the same loudness, folded into the AC3
    # encode so it costs no extra generation. Without this the world feed (mixed
    # far hotter than a broadcaster's commentary) lands ~8dB above the dub and
    # switching audio tracks jumps.
    gain_db, meas = (0.0, None) if args.target_lufs is None else \
        normalise_gain(raw, raw_args, args.target_lufs)
    if meas is not None:
        print(f"      loudness {meas:+.1f} LUFS -> {args.target_lufs:+.1f} "
              f"({gain_db:+.1f} dB)")
    vol = ["-filter:a", f"volume={gain_db:.2f}dB"] if abs(gain_db) > 0.05 else []
    run(["ffmpeg", "-v", "error", "-y", *raw_args, "-i", raw, *vol,
         "-c:a", "ac3", "-b:a", args.bitrate, ac3_out])
    if do_mux:
        label = f"'{dub_title}', {dub_lang}" if dub_title else dub_lang
        print(f"      muxing: reference + dub track ({label}) -> MKV...")
        mux_output(args.ref, ac3_out, out, dub_lang, dub_title,
                   args.ref_title, args.ref_lang, args.dub_default,
                   en_astream=en_astream)

    print("[6/6] verifying..." + (" (filled stretches excluded)"
                                  if fill_gain else ""))
    try:
        vconf, res = verify(out_audio, aud_en,
                            en_silent if fill_gain else None)
    except MemoryError:
        # The output is already muxed; only the self-check ran out of memory
        # (the full-length correlation on a 2h race). Skip it rather than lose
        # the run — the report, with the offset curve, is still worth writing.
        print("      verification SKIPPED: out of memory for the full-length "
              "correlation (the output itself is complete)")
        vconf, res = np.empty((0, 2)), np.array([])
    plaus = np.abs(res) < 1.0  # >1s = window matched elsewhere (repeated music)
    ok = np.abs(res[plaus]) < 0.05
    if len(res):
        print(f"      {ok.sum()}/{plaus.sum()} reliable windows within 50ms "
              f"(max residual {np.abs(res[plaus]).max() * 1000:.0f}ms)")
        for r in vconf[~plaus]:
            print(f"      note: window at {r[0]:.0f}s matched elsewhere "
                  f"({r[1] - r[0]:+.1f}s) — worth a separate check")
    else:
        print("      no reliable verification windows")

    # Independent continuity check on the final plan. The residual test above
    # cannot see a doubled or dropped stretch (it only asks whether audio sits
    # at the right place), so verify dub time is covered monotonically, once.
    dub_spans = sorted((s["ref_start"] - s["offset"], s["ref_end"] - s["offset"])
                       for s in segments)
    dup = [round(a_end - b_start, 3)
           for (a_start, a_end), (b_start, b_end)
           in zip(dub_spans, dub_spans[1:]) if b_start < a_end - 0.02]
    if dup:
        print(f"      WARNING: {len(dup)} dub overlap(s) survived to output "
              f"({', '.join(f'{d*1000:.0f}ms' for d in dup)}) — audio plays "
              f"twice; this is a bug, please report the source pair")
    elif overlaps_fixed:
        print(f"      continuity: {len(overlaps_fixed)} boundary overlap(s) "
              f"corrected before render, output is clean")
    else:
        print("      continuity: dub audio rendered once, no overlaps")

    # The residual test above asks whether the audio sits at the right place on
    # the timeline; it cannot tell whether it sits at the right place in the
    # file. Badly interleaved audio measures perfectly and still plays silent,
    # so read the finished file back and look.
    lag = interleave_check(out) if do_mux else []
    lag_mb = [round(x / 1e6, 1) for x in lag if x is not None]
    if lag_mb and max(lag_mb) > INTERLEAVE_MAX_MB:
        print(f"      WARNING: audio sits up to {max(lag_mb):.0f}MB from the "
              f"picture in the file — players read forward and will stutter or "
              f"fall silent; this is a bug, please report the source pair")
    elif lag_mb:
        print(f"      interleaving: audio within {max(lag_mb):.1f}MB of the "
              f"picture")

    report = {"dub": args.dub, "ref": args.ref, "output": out,
              "dub_lang": dub_lang, "dub_title": dub_title,
              "speed_factor": speed, "atempo_applied": atempo,
              "segments": segments,
              "dub_dropped": [[round(a, 2), round(b, 2)] for a, b in nl_dropped],
              "ref_silent": [[round(a, 2), round(b, 2)] for a, b in en_silent],
              "filled_from_ref": bool(args.fill and en_silent),
              "fill_gain": fill_gain,
              "loudness_lufs": meas,
              "loudness_gain_db": round(gain_db, 2),
              "target_lufs": args.target_lufs,
              "verify_windows_ok": int(ok.sum()) if len(res) else 0,
              "verify_windows_total": int(plaus.sum()) if len(res) else 0,
              "verify_anomalies": [[float(r[0]), float(r[1] - r[0])]
                                   for r in vconf[~plaus]] if len(res) else [],
              "overlaps_corrected": overlaps_fixed,
              "dub_overlaps_remaining": dup,
              "interleave_lag_mb": lag_mb,
              "ad_breaks": [[round(a, 2), round(b, 2)] for a, b in ad_breaks]}
    rp = args.report or os.path.splitext(out)[0] + ".report.json"
    with open(rp, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\ndone: {out}\nreport: {rp}")


if __name__ == "__main__":
    main()
