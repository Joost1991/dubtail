#!/usr/bin/env python3
"""Prototype: propose spot-on reclame-cut boundaries from a whisper transcript.

reclamevrij's yellow-PiP detector finds *roughly where* a break is, but its
edges land on the ad graphic, not on speech — so the commentator's "welkom
terug bij RTL GP" (which must stay) or a trailing jingle (which must go) end up
on the wrong side. This uses a faster-whisper transcript to place each cut on
the **commentator's speech edge** instead:

  cut start = end of his last words before the break   (jingle after -> gone)
  cut end   = start of his first words after the break  (leader before -> gone,
              "welkom terug bij RTL GP" kept)

The break itself is the run of ad speech in between: segments with no F1 content
(driver names, race terms, "RTL GP"). We take the maximal such run overlapping a
yellow-PiP anchor and read off the commentary segments bracketing it.

    python3 qc_breaks.py "race.mkv" transcript.srt

Prints, per break, the proposed [cut_start, cut_end] and the sentences on each
side so you can eyeball whether it is spot-on before it goes into reclamevrij.
"""
import re
import sys

import reclamevrij

# Commentary markers that ads never use: 2011 grid surnames (incl. the phonetic
# spellings faster-whisper produces — "Vette" for Vettel, "Weber", "Algezwari")
# plus a few race-broadcast phrases. Generic words (band, circuit, seconde) are
# left out on purpose: ads say them too ("Michelin banden", "circuit van
# Zandvoort").
_DRIVERS = (
    "vettel vette webber weber alonso massa hamilton button rosberg schumacher "
    "sutil petrov heidfeld kobayashi perez buemi alguersuari algezwari "
    "barrichello maldonado kovalainen trulli glock ambrosio liuzzi karthikeyan "
    "resta").split()
_RACE_PHRASES = ["welkom terug", "grote prijs", "vervolg", "terugkomen",
                 "silverstone", "safety car", "kwalificatie", "coureur",
                 "inhaal"]

# Ad fingerprints that commentary never has: calls-to-action, URLs, phone
# numbers, prices, brands, and the sponsor billboard that brackets every break.
_AD = ["mede mogelijk gemaakt", "0900", ".nl", " euro", "procent", "korting",
       "bel nu", "stap over", "abonnement", "kijk op", "gratis", "brochure",
       "bespaar", "tarieven", "aanbieding", "actie", "digitale tv", "digitaal tv",
       "gillette", "michelin", "mcdonald", "blue band", "pedigree", "ziggo",
       "eneco", "simpel", "access for all", "kia", "pearl", "neutral",
       "kpn", "renault", "hollands nieuw", "hollandsnieuwer", "mentos",
       "summertime", "deodorant", "rijklaar", "garantie",
       "stuurt jou", "sms gp", "3030", "gwk", "maak kans", "retourvlucht",
       "deelname bedraagt", "hans anders", "groningen", "telfort"]


def parse_srt(path):
    """-> list of (start_s, end_s, text)."""
    txt = open(path, encoding="utf-8-sig").read()
    out = []
    for blk in re.split(r"\n\s*\n", txt.strip()):
        m = re.search(r"(\d\d):(\d\d):(\d\d)[,.](\d\d\d)\s*-->\s*"
                      r"(\d\d):(\d\d):(\d\d)[,.](\d\d\d)", blk)
        if not m:
            continue
        g = list(map(int, m.groups()))
        s = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        e = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        text = " ".join(blk.split("\n")[2:]).strip()
        out.append((s, e, text))
    return out


def is_ad(text):
    return any(m in text.lower() for m in _AD)


def is_commentary(text):
    """A driver name or race-broadcast phrase — but not if the line also carries
    an ad fingerprint (kills the sponsor billboard 'RTL GP ... mede mogelijk
    gemaakt door' and ads that mention a driver-ish word)."""
    low = " " + text.lower() + " "
    if is_ad(text):
        return False
    words = set(re.findall(r"[a-zà-ÿ']+", low))
    return bool(words & set(_DRIVERS)) or any(p in low for p in _RACE_PHRASES)


def _mmss(s):
    return f"{int(s)//3600}:{int(s)%3600//60:02d}:{int(s)%60:02d}"


_NONSPEECH = re.compile(r"^[\s*_.\-,!?()]+$")


def is_speech(text):
    """Real spoken words, vs whisper's non-speech placeholder ('***', '[Muziek]',
    a bare jingle). Race wind-down talk that carries no driver name is still
    speech and must be kept; a music/leader marker is not."""
    t = text.strip()
    if not t or _NONSPEECH.match(t):
        return False
    if t.startswith("[") and t.endswith("]"):
        return False
    return bool(re.search(r"[a-zà-ÿ]{2,}", t.lower()))


def propose(segs, anchor, grace=12.0, tol=3.0):
    """Combine the yellow-PiP anchor (video ad detection) with the whisper
    transcript to place a cut on the commentator's exact speech edges.

    The PiP anchor (a, b) is the reliable *where* of the break: on RTL GP 2011
    the graphic appears within ~1s of his last word and clears within ~1s of his
    first word back. So the edges are those two PiP times, snapped to the nearest
    speech boundary the transcript gives:

      cut_start = end of the last real, non-ad speech that is still before the
                  graphic (a). His wind-down ("het hele veld op de slik, links en
                  rechts glibberen") lives here and is kept; the jingle after it,
                  and everything from a on, is the break.
      cut_end   = start of the first real, non-ad speech at/after the graphic
                  clears (b). That is the return, *whatever he says* — this does
                  not assume "welkom terug". Ad tails ("er gaat niets boven
                  Groningen") end before b and stay in the removed run.

    The commentary-bounded block only fixes the outer extent (so a long final
    break whose PiP flickers is still bounded by real F1 talk); a `grace` cap
    stops an unmarked opening ad from dragging the wind-down across the break."""
    a, b = anchor
    flags = [is_commentary(t) for _, _, t in segs]
    idx = [i for i, (s, e, _) in enumerate(segs) if e > a and s < b]
    if not idx:
        return None
    lo = hi = idx[len(idx) // 2]
    while lo > 0 and not flags[lo - 1]:
        lo -= 1
    while hi + 1 < len(segs) and not flags[hi + 1]:
        hi += 1
    before = segs[lo - 1] if lo > 0 else None       # last commentary before
    after = segs[hi + 1] if hi + 1 < len(segs) else None   # first after

    def keepable(i):
        return is_speech(segs[i][2]) and not is_ad(segs[i][2])

    # START — wind-down: real, non-ad speech at the block head still before `a`.
    lo2, i = lo, lo
    t0 = before[1] if before else segs[lo][0]
    while i <= hi and keepable(i) and segs[i][0] < a and segs[i][1] - t0 <= grace:
        lo2 = i + 1
        i += 1
    if lo2 > lo:
        before = segs[lo2 - 1]
    cut_start = before[1] if (lo2 > lo or before) else segs[lo][0]

    # END — return: first real, non-ad speech at/after the PiP clears (`b`). If
    # the return is worded without a driver/race term it lives inside the block
    # and is found here; otherwise the block ends on it and we take `after`.
    # The candidate is only trusted if no ad follows it in the block — else the
    # PiP cleared mid-break (a fragmented final break) and `b` landed on an ad
    # island, so we fall back to the first real commentary (`after`).
    hi2 = hi
    cut_end = after[0] if after else segs[hi][1]
    for i in range(lo2, hi + 1):
        if segs[i][0] >= b - tol and keepable(i):
            if not any(is_ad(segs[j][2]) for j in range(i, hi + 1)):
                cut_end, after, hi2 = segs[i][0], segs[i], i - 1
            break

    return cut_start, cut_end, before, segs[lo2:hi2 + 1], after


def main():
    src, srt = sys.argv[1], sys.argv[2]
    segs = parse_srt(srt)
    profile = reclamevrij.PROFILES[reclamevrij.DEFAULT_PROFILE]
    print("gele-PiP-detectie draaien voor de ankers...")
    anchors, _ = reclamevrij.detect(src, profile)
    print(f"{len(anchors)} anker(s)\n")

    for i, anc in enumerate(anchors, 1):
        r = propose(segs, anc)
        print(f"{'='*70}\nBREAK {i}  (geel-anker {_mmss(anc[0])}-{_mmss(anc[1])})")
        if not r:
            print("  geen transcript rond dit anker")
            continue
        cs, ce, before, ads, after = r
        print(f"  VOORGESTELDE KNIP: {_mmss(cs)}  ->  {_mmss(ce)}   "
              f"({ce-cs:.0f}s weg)")
        if before:
            print(f"  laatste woorden vóór (blijft): "
                  f"…{before[2][-70:]!r} [{_mmss(before[1])}]")
        print(f"  --- reclame ({len(ads)} zinnen, weg) ---")
        for s, e, t in ads[:2]:
            print(f"      {_mmss(s)}  {t[:60]}")
        if len(ads) > 3:
            print(f"      … ({len(ads)-3} meer)")
        if len(ads) > 2:
            s, e, t = ads[-1]
            print(f"      {_mmss(s)}  {t[:60]}")
        if after:
            print(f"  eerste woorden ná (blijft): "
                  f"[{_mmss(after[0])}] {after[2][:70]!r}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
