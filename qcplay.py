#!/usr/bin/env python3
"""qcplay — sync-QC player and cut editor for dubtail / reclamevrij.

Two modes, one zoomable timeline whose cut points you drag with the mouse.

Dub-QC (default): plays the BBC reference full-pane with the reclame-cut NL
feed as a PiP bottom-right (tab switches to side-by-side), the NL side
shifted per segment by the offsets from a dubtail --report. Within a segment the NL side runs in lockstep, at a cut it
jumps, in a gap it shows black while the FX track from the finished NL+FX
output plays underneath (the same audio the final mix carries there). A
mis-placed cut is obvious — and fixable:
drag the cut on the timeline (or nudge per key), shift the segment's offset,
split or delete it, and `w` writes *.report.edited.json. Apply it with

  python3 dubtail.py --segments-from <edited.json> ... (same args as before)

Reclame-QC (--ads): one video that still contains its ad breaks. The breaks
(detected by reclamevrij's profile scan, cached in *.breaks.json) show red on
the timeline and are skipped during playback (toggle `a`); drag their edges
frame-tight, add or delete breaks, and `w` writes *.breaks.json. Cut it with

  python3 reclamevrij.py <race.mkv> --breaks-from <breaks.json>

Nothing is composited or pre-rendered: forward-running decoders, each frame
downscaled on decode — playback stays smooth where an NLE stutters. The dub
audio plays aligned in both modes.

Usage:
  python3 qcplay.py 9                    # dub-QC round 9 (auto-discover)
  python3 qcplay.py 9 --ads              # reclame-QC on the round's NL original
  python3 qcplay.py --ads "01x02 - GP Australie 2011 - Race.mkv"
  python3 qcplay.py --bbc b.mkv --nl n.noads.mkv --report r.json

Keys: press `h` in the player. Mouse: click/drag timeline = seek, drag a cut
handle = move it, scroll = zoom, right-drag = pan, `f` = fit.
"""
import argparse
import bisect
import copy
import json
import os
import sys
import time

import av
import pygame

import f1dub    # reuse its per-round discovery

FWD_RESEEK = 1.5    # forward jumps larger than this reseek instead of decoding through
HUD_H = 100
MIN_SEG = 0.2       # segments may not be edited shorter than this (s)
MIN_BREAK = 1.0     # ad breaks may not be edited shorter than this (s)
ABUT = 0.05         # boundaries closer than this count as one cut and move together
GRAB_PX = 6         # horizontal grab distance for a cut handle
PIP_SCALE = 0.42    # NL PiP size relative to the BBC pane (like the Resolve QC)
PIP_MARGIN = 12     # px from the bottom-right corner


def legend(ads_mode):
    common_play = [
        ("AFSPELEN", None),
        ("spatie", "play / pauze"),
        ("← / →", "één frame stappen (pauzeert)"),
        ("[ / ]", "naar vorige / volgende cut"),
        (", / .", "-5s / +5s  (met shift: -60s / +60s)"),
        ("home", "naar begin"),
        ("m", "audio mute"),
    ] + ([] if ads_mode else [("tab", "NL als PiP ↔ naast elkaar")]) + [
        ("", ""),
        ("TIJDBALK", None),
        ("klik / sleep", "zoeken"),
        ("sleep handle", "cut verplaatsen (driehoekje boven de balk)"),
        ("scroll", "zoomen rond de muis"),
        ("rechts-slepen", "pannen    f: alles in beeld"),
        ("", ""),
    ]
    if ads_mode:
        edit = [
            ("BEWERKEN — reclameblok onder de playhead", None),
            ("a", "autoskip van reclame aan/uit"),
            ("n", "nieuw blok op de playhead (30s)"),
            ("u / i", "blokbegin ← / →  (0.1s · shift 1s · ctrl 20ms)"),
            ("o / p", "blokeind ← / →"),
            ("del", "verwijder blok"),
            ("z", "undo"),
            ("w", "schrijf *.breaks.json"),
        ]
    else:
        edit = [
            ("BEWERKEN — segment onder de playhead", None),
            ("= / -", "NL vooruit / achteruit  (40ms · shift 1s · ctrl 10ms)"),
            ("u / i", "segmentstart ← / →  (0.1s · shift 1s · ctrl 20ms)"),
            ("o / p", "segmenteind ← / →  (aangrenzende cut beweegt mee)"),
            ("x", "splits segment op de playhead"),
            ("del", "verwijder segment (wordt gap)"),
            ("z", "undo"),
            ("w", "schrijf *.report.edited.json"),
        ]
    return common_play + edit + [("", ""), ("h / F1", "deze hulp    q / esc: afsluiten")]


class VideoReader:
    """One forward-running decoder; at(t) yields a Surface for the frame at t.

    Never re-seeks per frame: continuous playback only pulls the next frame(s);
    a real container seek happens only on backward jumps or forward jumps
    > FWD_RESEEK (keyframe before the target, then decode forward to it)."""

    def __init__(self, path, size):
        self.ct = av.open(path)
        self.vs = self.ct.streams.video[0]
        self.vs.thread_type = "AUTO"
        self.fps = float(self.vs.average_rate)
        tb = self.vs.time_base
        self.start = float(self.vs.start_time * tb) if self.vs.start_time else 0.0
        self.dur = self.ct.duration / av.time_base if self.ct.duration else 0.0
        self.size = size
        self.it = self.ct.decode(self.vs)
        self.cur = None       # (time, av.VideoFrame) currently on screen
        self.nxt = None       # peeked successor
        self.eof = False
        self.surf = None      # cached converted surface of .cur

    def _pull(self):
        for f in self.it:
            if f.time is not None:
                return (f.time - self.start, f)
        return None

    def _seek(self, t):
        ts = int((max(t, 0.0) + self.start) / self.vs.time_base)
        try:
            self.ct.seek(ts, stream=self.vs, backward=True)
        except av.FFmpegError:
            pass
        self.it = self.ct.decode(self.vs)
        self.cur = self.nxt = None
        self.eof = False

    def at(self, t):
        eps = 0.25 / self.fps    # floor semantics: hold a frame until its successor is due
        if self.cur is None and self.nxt is None and not self.eof and t > FWD_RESEEK:
            self._seek(t)        # cold start: straight to t instead of decoding from 0
        if self.cur is not None and (self.cur[0] > t + eps or t > self.cur[0] + FWD_RESEEK):
            self._seek(t)
        while not self.eof:
            if self.nxt is None:
                self.nxt = self._pull()
                if self.nxt is None:
                    self.eof = True
                    break
            if self.nxt[0] <= t + eps:
                self.cur, self.nxt, self.surf = self.nxt, None, None
            else:
                break
        if self.cur is None:
            return None
        if self.surf is None:
            f = self.cur[1].reformat(width=self.size[0], height=self.size[1],
                                     format="rgb24", interpolation="FAST_BILINEAR")
            self.surf = pygame.image.frombuffer(f.to_ndarray().tobytes(),
                                                self.size, "RGB")
        return self.surf


class AudioPlayer:
    """Dub audio on a pygame channel, fed in 0.1 s chunks.

    Resyncs (seek + refill) whenever the audio clock jumps more than a frame —
    cuts, user seeks, offset edits, ad skips — and on slow drift; between
    those it just streams forward, so playback is gapless."""
    RATE = 48000
    CHUNK = 4800          # samples per queued Sound = 0.1 s

    def __init__(self, path, channel=0, lang=None, gain=1.0):
        self.ct = av.open(path)
        streams = list(self.ct.streams.audio)
        if lang:
            match = [s for s in streams
                     if (s.metadata.get("language") or "").lower() == lang]
            if not match:
                raise ValueError(f"geen audiospoor met taal '{lang}' in "
                                 f"{os.path.basename(path)}")
            self.st = match[0]
        else:
            self.st = streams[0]
        tb = self.st.time_base
        self.start = float(self.st.start_time * tb) if self.st.start_time else 0.0
        self.it = None
        self.res = None
        self.buf = bytearray()   # s16 stereo samples, head plays next
        self.next_t = None       # file time of buf's head
        self.prev = None         # requested time at the previous tick, to spot jumps
        self.ch = pygame.mixer.Channel(channel)
        self.gain = min(gain, 1.0)   # mixer can only attenuate
        self.vol = self.gain
        self.paused = False

    def _pump(self):
        f = next(self.it, None)
        if f is None:
            return False
        for rf in self.res.resample(f):
            self.buf += rf.to_ndarray().tobytes()
        return True

    def resync(self, t):
        self.ch.stop()
        self.buf.clear()
        self.next_t = t
        self.res = av.AudioResampler(format="s16", layout="stereo", rate=self.RATE)
        try:
            self.ct.seek(int((t + self.start) / self.st.time_base),
                         stream=self.st, backward=True)
        except av.FFmpegError:
            self.it = iter(())
            return
        self.it = self.ct.decode(self.st)
        first = None
        while True:
            f = next(self.it, None)
            if f is None:
                return
            ft = None if f.time is None else f.time - self.start
            if ft is not None and ft + f.samples / f.sample_rate <= t:
                continue                        # entirely before the target
            if first is None:
                first = t if ft is None else min(ft, t)
            for rf in self.res.resample(f):
                self.buf += rf.to_ndarray().tobytes()
            if ft is not None and ft + f.samples / f.sample_rate > t + 0.05:
                break
        del self.buf[:max(0, int((t - first) * self.RATE)) * 4]

    def set_muted(self, muted):
        self.vol = 0.0 if muted else self.gain
        self.ch.set_volume(self.vol)

    def tick(self, t, dt, playing):
        """dt: how far t advanced this tick if playback is continuous."""
        if t is None or not playing:
            if not self.paused:
                self.ch.pause()
                self.paused = True
            self.prev = t
            return
        jump = self.prev is not None and abs(t - self.prev - dt) > 0.035
        adrift = self.next_t is None or not (-0.05 <= self.next_t - t <= 0.45)
        if jump or adrift:
            self.resync(t)
        self.prev = t
        if self.paused:
            self.ch.unpause()
            self.paused = False
        need = self.CHUNK * 4                   # bytes per chunk
        while len(self.buf) < 2 * need and self.it is not None:
            if not self._pump():
                break
        while len(self.buf) >= need:
            if not self.ch.get_busy():
                put = self.ch.play
            elif self.ch.get_queue() is None:
                put = self.ch.queue
            else:
                break
            snd = pygame.mixer.Sound(buffer=bytes(self.buf[:need]))
            snd.set_volume(self.vol)
            put(snd)
            del self.buf[:need]
            self.next_t += self.CHUNK / self.RATE


class Timeline:
    """The zoomable timeline strip: maps time <-> pixels for a visible window
    [v0, v1] of the full duration."""

    def __init__(self, rect, dur):
        self.rect, self.dur = rect, max(dur, 1.0)
        self.v0, self.v1 = 0.0, self.dur

    @property
    def span(self):
        return self.v1 - self.v0

    def x_of(self, t):
        return self.rect.x + (t - self.v0) / self.span * self.rect.w

    def t_of(self, x):
        return self.v0 + (x - self.rect.x) / self.rect.w * self.span

    def _clamp(self):
        span = min(self.span, self.dur)
        self.v0 = min(max(self.v0, 0.0), self.dur - span)
        self.v1 = self.v0 + span

    def zoom(self, steps, anchor):
        new = min(max(self.span * 0.72 ** steps, 2.0), self.dur)
        r = (anchor - self.v0) / self.span
        self.v0 = anchor - r * new
        self.v1 = self.v0 + new
        self._clamp()

    def pan(self, dt_px):
        span = self.span
        self.v0 += dt_px * span / self.rect.w
        self.v1 = self.v0 + span
        self._clamp()

    def fit(self):
        self.v0, self.v1 = 0.0, self.dur

    def ensure_visible(self, t, frac=0.15):
        if not (self.v0 <= t <= self.v1):
            span = self.span
            self.v0 = t - frac * span
            self.v1 = self.v0 + span
            self._clamp()

    def follow(self, t):
        """During playback: keep the playhead inside the left 90% of the view."""
        if self.span < self.dur and (t > self.v0 + 0.9 * self.span or t < self.v0):
            self.ensure_visible(t)


# ---- dub mode: the editable segment plan ------------------------------------
# segments live as mutable [ref_start, ref_end, offset] lists, sorted

def load_report(path):
    rep = json.load(open(path))
    nl_a = rep.get("atempo_applied") or 1.0
    segs = sorted([float(s["ref_start"]), float(s["ref_end"]), float(s["offset"])]
                  for s in rep["segments"])
    return segs, nl_a


def seg_at(segs, t):
    starts = [s[0] for s in segs]
    i = bisect.bisect_right(starts, t) - 1
    return i if i >= 0 and t < segs[i][1] else None


def nudge_offset(segs, i, d):
    segs[i][2] += d
    return f"seg {i + 1}: offset {segs[i][2]:+.3f}s ({-d * 1000:+.0f}ms NL)"


def move_start(segs, i, d):
    s = segs[i]
    lo = 0.0
    paired = i > 0 and abs(segs[i - 1][1] - s[0]) < ABUT
    if paired:
        lo = segs[i - 1][0] + MIN_SEG           # the shared cut moves both ways
    elif i > 0:
        lo = segs[i - 1][1]
    new = min(max(s[0] + d, lo), s[1] - MIN_SEG)
    if paired:
        segs[i - 1][1] = new
    s[0] = new
    return f"cut -> {fmt_t(new)} (start seg {i + 1})"


def move_end(segs, i, d):
    s = segs[i]
    hi = float("inf")
    paired = i + 1 < len(segs) and abs(segs[i + 1][0] - s[1]) < ABUT
    if paired:
        hi = segs[i + 1][1] - MIN_SEG
    elif i + 1 < len(segs):
        hi = segs[i + 1][0]
    new = max(min(s[1] + d, hi), s[0] + MIN_SEG)
    if paired:
        segs[i + 1][0] = new
    s[1] = new
    return f"cut -> {fmt_t(new)} (eind seg {i + 1})"


def split_seg(segs, i, t):
    s = segs[i]
    if not (s[0] + MIN_SEG <= t <= s[1] - MIN_SEG):
        return None
    segs[i:i + 1] = [[s[0], t, s[2]], [t, s[1], s[2]]]
    return f"gesplitst op {fmt_t(t)} -> seg {i + 1} en {i + 2}"


def delete_seg(segs, i):
    del segs[i]
    return f"seg {i + 1} verwijderd (gap)"


def grab_seg_boundary(segs, c):
    """Which boundary does a grab at time c take? Prefer an end (its move
    pairs with an abutting next start automatically)."""
    for i, s in enumerate(segs):
        if abs(s[1] - c) < ABUT:
            return ("end", i)
    for i, s in enumerate(segs):
        if abs(s[0] - c) < ABUT:
            return ("start", i)
    return None


def save_edited(orig_report, segs, ref_dur):
    """Write the edited plan next to the original as *.report.edited.json,
    with segments and the recomputed ref_silent gaps swapped in."""
    rep = json.load(open(orig_report))
    rep["segments"] = [{"ref_start": s[0], "ref_end": s[1], "offset": s[2]}
                       for s in segs]
    edges = ([(0.0, segs[0][0])]
             + [(a[1], b[0]) for a, b in zip(segs, segs[1:])]
             + [(segs[-1][1], max(ref_dur, segs[-1][1]))])
    rep["ref_silent"] = [[round(a, 2), round(b, 2)]
                         for a, b in edges if b - a >= 0.5]
    rep["edited_by"] = "qcplay"
    out = (orig_report[:-len(".report.json")] + ".report.edited.json"
           if orig_report.endswith(".report.json")
           else orig_report + ".edited.json")
    with open(out, "w") as f:
        json.dump(rep, f, indent=2)
    return out


# ---- ads mode: the editable break list --------------------------------------
# breaks live as mutable [start, end] lists, sorted, non-overlapping

def break_at(breaks, t):
    for i, (x, y) in enumerate(breaks):
        if x <= t < y:
            return i
    return None


def move_break_edge(breaks, i, which, d, dur):
    b = breaks[i]
    if which == 0:
        lo = breaks[i - 1][1] if i else 0.0
        b[0] = min(max(b[0] + d, lo), b[1] - MIN_BREAK)
        return f"break {i + 1} begin -> {fmt_t(b[0])}"
    hi = breaks[i + 1][0] if i + 1 < len(breaks) else dur
    b[1] = max(min(b[1] + d, hi), b[0] + MIN_BREAK)
    return f"break {i + 1} eind -> {fmt_t(b[1])}"


def add_break(breaks, t, dur, length=30.0):
    if break_at(breaks, t) is not None:
        return None
    nxt = min((b[0] for b in breaks if b[0] > t), default=dur)
    end = min(t + length, nxt, dur)
    if end - t < MIN_BREAK:
        return None
    breaks.append([t, end])
    breaks.sort()
    return f"nieuw blok {fmt_t(t)} - {fmt_t(end)}"


def delete_break(breaks, i):
    a, b = breaks[i]
    del breaks[i]
    return f"blok {fmt_t(a)}-{fmt_t(b)} verwijderd"


def grab_break_edge(breaks, c):
    for i, b in enumerate(breaks):
        for which in (0, 1):
            if abs(b[which] - c) < ABUT:
                return (i, which)
    return None


def breaks_json_path(video):
    return os.path.splitext(video)[0] + ".breaks.json"


def save_breaks(video, breaks, dur, profile):
    out = breaks_json_path(video)
    with open(out, "w") as f:
        json.dump({"profile": profile, "duration": round(dur, 2),
                   "ad_breaks": [[round(a, 3), round(b, 3)] for a, b in breaks],
                   "edited_by": "qcplay"}, f, indent=2)
    return out


def load_or_detect_breaks(video, profile_name):
    p = breaks_json_path(video)
    if os.path.exists(p):
        data = json.load(open(p))
        file_dur = f1dub.duration(video)
        json_dur = float(data.get("duration") or 0)
        if file_dur and abs(json_dur - file_dur) > 0.05 * file_dur:
            print(f"cache {os.path.basename(p)} dekt maar {json_dur:.0f}s van "
                  f"{file_dur:.0f}s (afgebroken scan?) — opnieuw scannen...")
        else:
            print(f"breaks: {os.path.basename(p)} "
                  f"({len(data['ad_breaks'])} blokken)")
            return [[float(a), float(b)] for a, b in data["ad_breaks"]]
    import reclamevrij
    print(f"geen {os.path.basename(p)} — reclame scannen "
          f"(profiel {profile_name}, 1 fps, even geduld)...")
    ivals, scan_dur = reclamevrij.detect(video, reclamevrij.PROFILES[profile_name])
    breaks = [[float(a), float(b)] for a, b in ivals]
    save_breaks(video, breaks, scan_dur, profile_name)   # cache the slow scan
    print(f"  {len(breaks)} blokken gevonden -> {os.path.basename(p)}")
    return breaks


def find_round(round_no, d, ads):
    nl_orig, bbc, _fx, noads = f1dub.discover(round_no, d)
    if ads:
        if not nl_orig:
            sys.exit(f"geen NL-origineel (met reclame) gevonden voor ronde "
                     f"{round_no} — geef het pad expliciet: --ads <mkv>")
        return nl_orig, None, None
    nl = noads or nl_orig
    if not (bbc and nl):
        sys.exit(f"kon ronde {round_no} niet vinden (bbc={bool(bbc)} nl={bool(nl)})")
    report = os.path.splitext(bbc)[0] + ".NL+FX.report.json"
    if not os.path.exists(report):
        sys.exit(f"report ontbreekt: {report}\n"
                 "(draai eerst f1dub of make_qc_fcpxml voor deze ronde)")
    return nl, bbc, report


def fmt_t(t):
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:06.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("round", type=int, nargs="?")
    ap.add_argument("--dir", default="F:/f1")
    ap.add_argument("--bbc")
    ap.add_argument("--nl")
    ap.add_argument("--report")
    ap.add_argument("--ads", nargs="?", const=True, metavar="MKV",
                    help="reclame-QC modus: één video mét reclame; detecteer/"
                         "bewerk de reclameblokken (zonder pad: het NL-"
                         "origineel van de opgegeven ronde)")
    ap.add_argument("--profile", default="rtlgp",
                    help="reclamevrij-profiel voor de detectie (default rtlgp)")
    ap.add_argument("--fx", metavar="MKV",
                    help="bron voor de FX-audio die in de gaps speelt "
                         "(default: de *.NL+FX.mkv naast het report, zxx-spoor)")
    ap.add_argument("--height", type=int, default=540,
                    help="height of each video pane (default 540)")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--bench", type=float, metavar="SECONDS",
                    help="headless-ish benchmark: play N timeline seconds "
                         "unpaced, print the achieved fps, exit")
    a = ap.parse_args()

    ads_mode = a.ads is not None
    segs, nl_a, breaks, report, bbc_path = [], 1.0, [], None, None
    if ads_mode:
        nl_path = a.ads if isinstance(a.ads, str) else None
        if nl_path is None:
            if a.round is None:
                ap.error("geef een rondenummer of --ads <mkv>")
            nl_path, _, _ = find_round(a.round, a.dir, ads=True)
        breaks = load_or_detect_breaks(nl_path, a.profile)
    elif a.bbc and a.nl and a.report:
        nl_path, bbc_path, report = a.nl, a.bbc, a.report
    elif a.round is not None:
        nl_path, bbc_path, report = find_round(a.round, a.dir, ads=False)
        if a.report:
            report = a.report
    else:
        ap.error("geef een rondenummer, --ads <mkv>, of --bbc/--nl/--report")

    if not ads_mode:
        segs, nl_a = load_report(report)
        edited = (report[:-len(".report.json")] + ".report.edited.json"
                  if report.endswith(".report.json") else report + ".edited.json")
        if os.path.exists(edited) and os.path.abspath(report) != os.path.abspath(edited):
            print(f"let op: {os.path.basename(edited)} bestaat al "
                  f"(open met --report om daarop verder te werken)")
        print(f"BBC    {os.path.basename(bbc_path)}")
    print(f"NL     {os.path.basename(nl_path)}")
    if report:
        print(f"report {os.path.basename(report)}  "
              f"({len(segs)} segments, atempo {nl_a})")

    side_h = a.height
    side_w = round(side_h * 16 / 9)
    pip = not ads_mode                           # dub-QC opens as PiP; tab toggles
    pip_size = (round(side_w * PIP_SCALE), round(side_h * PIP_SCALE))
    win_w = side_w if (ads_mode or pip) else 2 * side_w
    pygame.mixer.pre_init(AudioPlayer.RATE, -16, 2, 1024)
    pygame.init()
    screen = pygame.display.set_mode((win_w, side_h + HUD_H))
    pygame.display.set_caption(
        ("qcplay [reclame] — " if ads_mode else "qcplay — ")
        + os.path.basename(nl_path))
    pygame.key.set_repeat(300, 40)
    font = pygame.font.SysFont("consolas,menlo,monospace", 16)
    small = pygame.font.SysFont("consolas,menlo,monospace", 13)
    big = pygame.font.SysFont("consolas,menlo,monospace", 28, bold=True)

    nl = VideoReader(nl_path, pip_size if pip else (side_w, side_h))
    bbc = None if ads_mode else VideoReader(bbc_path, (side_w, side_h))
    dur = nl.dur if ads_mode else max(bbc.dur, max(s[1] for s in segs))
    audio = fx_audio = None
    if not a.no_audio and not a.bench:
        try:
            audio = AudioPlayer(nl_path)
        except Exception as e:
            print(f"geen audio ({e}); verder zonder")
    if audio and not ads_mode:
        # the finished output carries the FX track aligned to the BBC
        # timeline (zxx); play it in the gaps, like the final mix does
        fx_src = a.fx or (report[:-len(".report.json")] + ".mkv"
                          if report.endswith(".report.json") else None)
        if fx_src and os.path.exists(fx_src):
            try:
                fx_audio = AudioPlayer(fx_src, channel=1, lang="zxx")
                print(f"FX     {os.path.basename(fx_src)} (in de gaps)")
            except Exception as e:
                print(f"geen FX-audio ({e}); gaps blijven stil")
        else:
            print("geen NL+FX-output gevonden; gaps blijven stil "
                  "(--fx voor een expliciete bron)")

    tl = Timeline(pygame.Rect(8, side_h + 52, win_w - 16, 20), dur)
    fps_master = bbc.fps if bbc else nl.fps
    tick_dt = 1.0 / fps_master
    t = 0.0
    playing = True
    muted = False
    skip_ads = True
    drag = None          # ("seek",) | ("pan", last_x) | ("cut", grab) | ("edge", i, w)
    show_help = False
    modified = False
    quit_armed = False
    undo_stack = []
    msg, msg_until = "", 0.0
    clock = pygame.time.Clock()

    def model():
        return breaks if ads_mode else segs

    def cut_times():
        if ads_mode:
            return sorted(x for b in breaks for x in b)
        return sorted({round(x, 3) for s in segs for x in (s[0], s[1])})

    cuts = cut_times()

    if a.bench is not None:                     # start just before the first cut
        t = max(0.0, (cuts[1] if len(cuts) > 1 else 0.0) - 3.0)
        bench_ticks = int(a.bench * fps_master)
        bench_t0 = time.perf_counter()
        ticks = 0

    def say(text, secs=2.5):
        nonlocal msg, msg_until
        msg, msg_until = text, time.monotonic() + secs

    def seek_to(tt):
        nonlocal t
        t = min(max(tt, 0.0), dur)
        tl.ensure_visible(t)

    def push_undo():
        undo_stack.append(copy.deepcopy(model()))
        del undo_stack[:-100]

    def apply_edit(res, pushed=False):
        """Book an edit result: None rolls back, a message commits."""
        nonlocal modified, cuts
        if res is None:
            if pushed:
                undo_stack.pop()
            say("kan niet (te kort / overlapt)")
            return
        modified = True
        cuts = cut_times()
        say(res)

    def edit(op):
        """Run one edit op against the segment/break under the playhead."""
        i = break_at(breaks, t) if ads_mode else seg_at(segs, t)
        if i is None:
            say("geen blok onder de playhead" if ads_mode
                else "geen segment onder de playhead")
            return
        push_undo()
        apply_edit(op(i), pushed=True)

    running = True
    while running:
        mx, my = pygame.mouse.get_pos()
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.MOUSEWHEEL:
                anchor = tl.t_of(mx) if tl.rect.collidepoint(mx, my) else t
                tl.zoom(ev.y, min(max(anchor, 0.0), dur))
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 3 \
                    and my >= side_h:
                drag = ("pan", ev.pos[0])
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 \
                    and tl.rect.y - 12 <= ev.pos[1] <= tl.rect.bottom + 2:
                grabbed = None
                for c in cuts:
                    if tl.v0 <= c <= tl.v1 and abs(tl.x_of(c) - ev.pos[0]) <= GRAB_PX:
                        grabbed = (grab_break_edge(breaks, c) if ads_mode
                                   else grab_seg_boundary(segs, c))
                        break
                if grabbed is not None:
                    push_undo()
                    drag = ("edge",) + grabbed if ads_mode else ("cut", grabbed)
                else:
                    drag = ("seek",)
                    seek_to(tl.t_of(ev.pos[0]))
            elif ev.type == pygame.MOUSEBUTTONUP:
                drag = None
            elif ev.type == pygame.MOUSEMOTION and drag:
                if drag[0] == "seek":
                    seek_to(tl.t_of(ev.pos[0]))
                elif drag[0] == "pan":
                    tl.pan(drag[1] - ev.pos[0])
                    drag = ("pan", ev.pos[0])
                elif drag[0] == "cut":
                    which, i = drag[1]
                    cur = segs[i][1] if which == "end" else segs[i][0]
                    mv = move_end if which == "end" else move_start
                    apply_edit(mv(segs, i, tl.t_of(ev.pos[0]) - cur))
                elif drag[0] == "edge":
                    _, i, which = drag
                    apply_edit(move_break_edge(breaks, i, which,
                                               tl.t_of(ev.pos[0]) - breaks[i][which],
                                               dur))
            elif ev.type == pygame.KEYDOWN:
                shift = ev.mod & pygame.KMOD_SHIFT
                ctrl = ev.mod & pygame.KMOD_CTRL
                if ev.key != pygame.K_q:
                    quit_armed = False
                if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                    if modified and not quit_armed and ev.key == pygame.K_q:
                        quit_armed = True
                        say("onopgeslagen wijzigingen — w om te schrijven, "
                            "nogmaals q om weg te gooien", 5)
                    else:
                        running = False
                elif ev.key in (pygame.K_h, pygame.K_F1):
                    show_help = not show_help
                elif ev.key == pygame.K_SPACE:
                    playing = not playing
                elif ev.key == pygame.K_LEFT:
                    playing = False
                    seek_to(t - tick_dt)
                elif ev.key == pygame.K_RIGHT:
                    playing = False
                    seek_to(t + tick_dt)
                elif ev.key == pygame.K_LEFTBRACKET:
                    i = bisect.bisect_left(cuts, t - 1e-3) - 1
                    if i >= 0:
                        seek_to(cuts[i])
                elif ev.key == pygame.K_RIGHTBRACKET:
                    i = bisect.bisect_right(cuts, t + 1e-3)
                    if i < len(cuts):
                        seek_to(cuts[i])
                elif ev.key == pygame.K_COMMA:
                    seek_to(t - (60 if shift else 5))
                elif ev.key == pygame.K_PERIOD:
                    seek_to(t + (60 if shift else 5))
                elif ev.key == pygame.K_HOME:
                    seek_to(0)
                elif ev.key == pygame.K_f:
                    tl.fit()
                elif ev.key == pygame.K_TAB and not ads_mode:
                    pip = not pip
                    win_w = side_w if pip else 2 * side_w
                    screen = pygame.display.set_mode((win_w, side_h + HUD_H))
                    tl.rect.w = win_w - 16
                    nl.size = pip_size if pip else (side_w, side_h)
                    nl.surf = None
                    say("PiP" if pip else "naast elkaar", 1.5)
                elif ev.key == pygame.K_m and audio:
                    muted = not muted
                    audio.set_muted(muted)
                    if fx_audio:
                        fx_audio.set_muted(muted)
                    say("audio " + ("uit" if muted else "aan"), 1.5)
                elif ev.key == pygame.K_z:
                    if undo_stack:
                        model()[:] = undo_stack.pop()
                        cuts = cut_times()
                        modified = True
                        say("undo")
                    else:
                        say("niets om ongedaan te maken")
                elif ev.key == pygame.K_w:
                    if ads_mode:
                        out = save_breaks(nl_path, breaks, dur, a.profile)
                        cmd = (f"python reclamevrij.py \"{nl_path}\" "
                               f"--breaks-from \"{out}\"")
                    else:
                        out = save_edited(report, segs, dur)
                        cmd = f"python dubtail.py --segments-from \"{out}\" ..."
                    modified = False
                    say(f"geschreven: {os.path.basename(out)}", 4)
                    print(f"geschreven: {out}\ntoepassen:  {cmd}")
                elif ev.key in (pygame.K_u, pygame.K_i):
                    step = 0.02 if ctrl else 1.0 if shift else 0.1
                    if ev.key == pygame.K_u:
                        step = -step
                    if ads_mode:
                        edit(lambda i: move_break_edge(breaks, i, 0, step, dur))
                    else:
                        edit(lambda i: move_start(segs, i, step))
                elif ev.key in (pygame.K_o, pygame.K_p):
                    step = 0.02 if ctrl else 1.0 if shift else 0.1
                    if ev.key == pygame.K_o:
                        step = -step
                    if ads_mode:
                        edit(lambda i: move_break_edge(breaks, i, 1, step, dur))
                    else:
                        edit(lambda i: move_end(segs, i, step))
                elif ev.key in (pygame.K_DELETE, pygame.K_BACKSPACE):
                    edit((lambda i: delete_break(breaks, i)) if ads_mode
                         else (lambda i: delete_seg(segs, i)))
                # --- mode-specific ---
                elif ads_mode and ev.key == pygame.K_a:
                    skip_ads = not skip_ads
                    say("autoskip " + ("aan" if skip_ads else "uit"), 1.5)
                elif ads_mode and ev.key == pygame.K_n:
                    push_undo()
                    apply_edit(add_break(breaks, t, dur), pushed=True)
                elif not ads_mode and ev.key in (pygame.K_EQUALS, pygame.K_KP_PLUS,
                                                 pygame.K_MINUS, pygame.K_KP_MINUS):
                    step = 0.01 if ctrl else 1.0 if shift else 0.04
                    if ev.key in (pygame.K_EQUALS, pygame.K_KP_PLUS):
                        step = -step             # NL vooruit = offset omlaag
                    edit(lambda i: nudge_offset(segs, i, step))
                elif not ads_mode and ev.key == pygame.K_x:
                    edit(lambda i: split_seg(segs, i, t))

        if playing:
            t += tick_dt
            if ads_mode and skip_ads:
                bi = break_at(breaks, t)
                if bi is not None:
                    t = breaks[bi][1]
            if t >= dur:
                t, playing = dur, False
            tl.follow(t)

        # per-mode mapping: what to show and hear
        if ads_mode:
            bi = break_at(breaks, t)
            nl_t = t
            surf_l, surf_r = nl.at(t), None
            audio_t = None if (bi is not None and skip_ads and playing) else t
        else:
            si = seg_at(segs, t)
            nl_t = None
            if si is not None:
                cand = (t - segs[si][2]) * nl_a
                if 0.0 <= cand <= (nl.dur or cand):
                    nl_t = cand
            surf_l = bbc.at(t)
            surf_r = nl.at(nl_t) if nl_t is not None else None
            audio_t = nl_t
        if audio:
            audio.tick(audio_t, tick_dt * nl_a, playing)
        if fx_audio:                            # complement of the NL: the gaps
            fx_audio.tick(t if audio_t is None else None, tick_dt, playing)

        screen.fill((0, 0, 0))
        if surf_l:
            screen.blit(surf_l, (0, 0))
        if not ads_mode and pip:
            pw, ph = nl.size
            px, py = win_w - pw - PIP_MARGIN, side_h - ph - PIP_MARGIN
            if surf_r:
                screen.blit(surf_r, (px, py))
                pygame.draw.rect(screen, (210, 210, 220),
                                 (px - 1, py - 1, pw + 2, ph + 2), 1)
            else:
                pygame.draw.rect(screen, (8, 8, 10), (px, py, pw, ph))
                pygame.draw.rect(screen, (255, 180, 60),
                                 (px - 1, py - 1, pw + 2, ph + 2), 1)
                lbl = font.render("GAP — geen NL", True, (255, 180, 60))
                screen.blit(lbl, lbl.get_rect(center=(px + pw // 2, py + ph // 2)))
        elif not ads_mode:
            if surf_r:
                screen.blit(surf_r, (side_w, 0))
            else:
                lbl = big.render("GAP — geen NL", True, (255, 180, 60))
                screen.blit(lbl, lbl.get_rect(center=(side_w * 3 // 2, side_h // 2)))
        elif bi is not None:                     # inside a marked ad break
            pygame.draw.rect(screen, (220, 60, 50), (0, 0, side_w, side_h), 6)
            lbl = big.render(
                f"RECLAME {bi + 1}/{len(breaks)}  "
                f"{fmt_t(breaks[bi][0])} - {fmt_t(breaks[bi][1])}",
                True, (255, 90, 80))
            screen.blit(lbl, lbl.get_rect(center=(side_w // 2, 24)))

        # HUD: readout, message line, zoomable timeline
        if ads_mode:
            total = sum(b - a_ for a_, b in breaks)
            where = (f"blok {bi + 1}/{len(breaks)}" if bi is not None else "race")
            seg_txt = (f"{where}   {len(breaks)} blokken, {total / 60:.1f} min "
                       f"reclame   skip {'aan' if skip_ads else 'UIT'}")
        elif si is not None:
            seg_txt = (f"seg {si + 1}/{len(segs)}  offset +{segs[si][2]:.2f}s  "
                       f"NL {fmt_t(nl_t) if nl_t is not None else '--'}")
        else:
            seg_txt = "GAP (geen NL" + (" — FX speelt)" if fx_audio else ")")
        state = " >" if playing else "||"
        txt = (f"{state} {fmt_t(t)} / {fmt_t(dur)}   {seg_txt}   "
               f"{clock.get_fps():4.1f} fps"
               f"{'   [muted]' if muted else ''}{'   *gewijzigd*' if modified else ''}")
        hi_col = (255, 90, 80) if ads_mode and bi is not None else \
                 (255, 180, 60) if not ads_mode and si is None else (225, 225, 225)
        screen.blit(font.render(txt, True, hi_col), (8, side_h + 6))
        if time.monotonic() < msg_until:
            screen.blit(font.render(msg, True, (140, 220, 140)), (8, side_h + 28))
        else:
            screen.blit(font.render(
                "h = hulp   ·   sleep de driehoekjes om cuts te verplaatsen   "
                "·   scroll = zoom", True, (110, 110, 120)), (8, side_h + 28))

        bar = tl.rect
        pygame.draw.rect(screen, (42, 42, 48), bar)
        if ads_mode:
            for k, (x0t, x1t) in enumerate(breaks):
                x0 = max(bar.x, int(tl.x_of(x0t)))
                x1 = min(bar.right, int(tl.x_of(x1t)))
                if x1 > x0:
                    col = (235, 90, 80) if k == bi else (170, 60, 55)
                    pygame.draw.rect(screen, col, (x0, bar.y, max(x1 - x0, 1), bar.h))
        else:
            for k, s in enumerate(segs):
                x0 = max(bar.x, int(tl.x_of(s[0])))
                x1 = min(bar.right, int(tl.x_of(s[1])))
                if x1 > x0:
                    col = (108, 160, 235) if k == si else (66, 122, 200)
                    pygame.draw.rect(screen, col, (x0, bar.y, max(x1 - x0, 1), bar.h))
        for c in cuts:
            if tl.v0 <= c <= tl.v1:
                x = int(tl.x_of(c))
                pygame.draw.line(screen, (225, 225, 235),
                                 (x, bar.y), (x, bar.bottom - 1))
                pygame.draw.polygon(screen, (225, 225, 235),
                                    [(x - 5, bar.y - 9), (x + 5, bar.y - 9),
                                     (x, bar.y - 1)])
        if tl.v0 <= t <= tl.v1:
            x = int(tl.x_of(t))
            pygame.draw.line(screen, (255, 70, 70),
                             (x, bar.y - 3), (x, bar.bottom + 2), 2)
        if tl.span < dur - 0.5:                  # zoomed: show the visible range
            screen.blit(small.render(fmt_t(tl.v0), True, (150, 150, 160)),
                        (bar.x, bar.bottom + 3))
            r = small.render(f"{fmt_t(tl.v1)}   (zoom {dur / tl.span:.0f}x)",
                             True, (150, 150, 160))
            screen.blit(r, (bar.right - r.get_width(), bar.bottom + 3))

        if show_help:
            entries = legend(ads_mode)
            pane = pygame.Surface((640, 24 * len(entries) + 28), pygame.SRCALPHA)
            pane.fill((12, 12, 16, 230))
            y = 14
            for key, desc in entries:
                if desc is None:                 # section header
                    pane.blit(font.render(key, True, (255, 200, 90)), (16, y))
                elif key or desc:
                    pane.blit(font.render(key, True, (140, 200, 255)), (24, y))
                    pane.blit(font.render(desc, True, (225, 225, 225)), (170, y))
                y += 24
            screen.blit(pane,
                        pane.get_rect(center=(win_w // 2, (side_h + HUD_H) // 2)))

        pygame.display.flip()

        if a.bench is not None:
            ticks += 1
            if ticks >= bench_ticks:
                el = time.perf_counter() - bench_t0
                print(f"bench: {ticks} ticks in {el:.2f}s = {ticks / el:.1f} fps "
                      f"({ticks / el / fps_master:.2f}x realtime)")
                running = False
        else:
            clock.tick(fps_master)

    pygame.quit()


if __name__ == "__main__":
    main()
