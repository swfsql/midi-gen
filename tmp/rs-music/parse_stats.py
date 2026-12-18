#!/usr/bin/env python3
"""Parse tmp/OldScapeMusic-statistics.html, link all 415 corpus .mid files,
extract basic MIDI stats, and write tmp/rs-music/corpus_stats.json.
"""

import json
import math
import os
import re
import sys

ROOT = "/shared/projects/midi-gen"
HTML_PATH = os.path.join(ROOT, "tmp/OldScapeMusic-statistics.html")
CORPUS_DIR = "/shared/data/runescape"
OUT_PATH = os.path.join(ROOT, "tmp/rs-music/corpus_stats.json")

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from midi_stat import parse as midi_parse  # noqa: E402

LINE_RE = re.compile(
    r'title:\s*"([^"]+)"'
    r'.*?age:\s*"([^"]+)"'
    r'.*?duration:\s*"([^"]+)"'
    r'.*?comments:\s*"([^"]*)"'
    r'.*?likes:\s*"([^"]*)"'
    r'.*?views:\s*"([^"]*)"'
    r'.*?older:\s*(true|false)'
    r'.*?outdated:\s*(true|false)'
)

# Verified filename typo / alternate-title mappings -> normalized HTML title
MANUAL_ALIASES = {
    "alls fairy in lovenwar": "alls fairy in love and war",
    "brew ho ho": "brew hoo hoo",
    "cave of beasts": "cave of the beasts",
    "chef surprise": "chef surprize",
    "davy jones locker": "davy joness locker",
    "etceteria": "etcetera",
    "groundscape (aka garden theme)": "ground scape",
    "land of the dwraves": "land of the dwarves",
    "mad eadger": "mad eadgar",
    "nightwalk": "lightwalk",
    "pharoahs tomb": "pharaohs tomb",
    "privates of peril": "pirates of peril",
    "scape main (aka desert or new theme)": "scape main",
    "scape original (aka old theme)": "scape original",
    "scape santa(aka chrismas theme)": "scape santa",
    "scape scared (aka halloween theme)": "scape scared",
    "spirits of the elid": "spirits of elid",
    "strom brew": "storm brew",
    "subteranea": "subterranea",
    "tale of kaledagrim": "tale of keldagrim",
    "talkng forest": "talking forest",
    "the geine": "the genie",
    "tommorow": "tomorrow",
    "zorge dance": "zogre dance",
}

# Meme-discounted view caps (user note: Sea Shanty2 had viral meme inflation)
MEME_DISCOUNT_CAP = {
    "sea shanty2": 200_000,
    "sea shanty": 150_000,
}


def norm_name(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"^runescape-", "", s)
    s = re.sub(r"\.mid$", "", s)
    s = s.replace("'", "").replace("’", "").replace(".", "").replace(",", "")
    s = s.replace("&", "and").replace("!", "").replace("?", "").replace("-", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def norm_compact(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", norm_name(s))


def parse_int(s: str) -> int:
    digits = re.sub(r"[^0-9]", "", s)
    return int(digits) if digits else 0


def parse_age_years(s: str) -> float:
    m = re.search(r"(\d+)\s*year", s)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+)\s*month", s)
    if m:
        return max(0.5, float(m.group(1)) / 12.0)
    return 13.0


def parse_html(path: str):
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            m = LINE_RE.search(s)
            if not m:
                continue
            title, age, dur, comments, likes, views, older, outdated = m.groups()
            entries.append(
                {
                    "title": title,
                    "norm": norm_name(title),
                    "compact": norm_compact(title),
                    "views": parse_int(views),
                    "likes": parse_int(likes),
                    "comments": parse_int(comments),
                    "duration": dur,
                    "age": age,
                    "age_years": parse_age_years(age),
                    "older": older == "true",
                    "outdated": outdated == "true",
                }
            )
    return entries


def midi_summary(path: str):
    """Fast summary: slices (24 PPQ, K=12, wait=48), melodic/drum notes, voices, beats."""
    try:
        div, evs = midi_parse(path)
    except Exception as e:
        return {"parse_ok": False, "error": str(e)}
    prog = [0] * 16
    voices = set()
    by_tick = {}
    mel_n = 0
    drum_n = 0
    for (a, ch, kind, key, _v) in evs:
        if kind == "prog":
            prog[ch] = key
        elif kind == "on":
            t = round(a * 24 / div)
            if ch == 9:
                drum_n += 1
                by_tick.setdefault(t, set()).add(("D", key))
            else:
                mel_n += 1
                voices.add((ch, prog[ch]))
                by_tick.setdefault(t, set()).add((ch, prog[ch], key))
    ticks = sorted(by_tick)
    slices = 0
    prev = 0
    for t in ticks:
        gap = max(0, t - prev)
        slices += max(0, (gap - 1) // 48)
        slices += max(1, (len(by_tick[t]) + 11) // 12)
        prev = t
    beats = (ticks[-1] / 24.0) if ticks else 0.0
    return {
        "parse_ok": True,
        "slices_approx": slices,
        "melodic_notes": mel_n,
        "drum_notes": drum_n,
        "voices": len(voices),
        "programs": len({p for (_c, p) in voices}),
        "beats": round(beats, 1),
    }


def main():
    entries = parse_html(HTML_PATH)

    # Combine duplicate uploads for the same title (e.g. outdated 13y + newer 6y) by summing views/likes/comments
    # while preserving primary title and metadata.
    by_norm = {}
    for e in entries:
        k = e["norm"]
        if k not in by_norm:
            by_norm[k] = dict(e)
        else:
            cur = by_norm[k]
            cur["views"] += e["views"]
            cur["likes"] += e["likes"]
            cur["comments"] += e["comments"]
            cur["age_years"] = max(cur["age_years"], e["age_years"])

    by_compact = {norm_compact(k): v for k, v in by_norm.items()}

    mid_files = sorted(f for f in os.listdir(CORPUS_DIR) if f.endswith(".mid"))
    records = []
    unmatched = []

    for fname in mid_files:
        n = norm_name(fname)
        c = norm_compact(fname)
        target_n = MANUAL_ALIASES.get(n, n)
        hit = by_norm.get(target_n) or by_compact.get(norm_compact(target_n)) or by_compact.get(c)
        if hit is None:
            unmatched.append(fname)
            continue

        raw_views = hit["views"]
        meme_cap = MEME_DISCOUNT_CAP.get(hit["norm"])
        adj_views = min(raw_views, meme_cap) if meme_cap is not None else raw_views
        # Normalize lightly by age (most tracks are 12-13y old; a few newer uploads get fair credit)
        views_per_year = adj_views / max(hit["age_years"], 1.0)
        like_rate = hit["likes"] / max(raw_views, 1)

        ms = midi_summary(os.path.join(CORPUS_DIR, fname))
        records.append(
            {
                "file": fname,
                "title": hit["title"],
                "views": raw_views,
                "adj_views": adj_views,
                "meme_discounted": meme_cap is not None,
                "views_per_year": round(views_per_year, 1),
                "likes": hit["likes"],
                "comments": hit["comments"],
                "like_rate": round(like_rate, 5),
                "age": hit["age"],
                "age_years": hit["age_years"],
                "duration": hit["duration"],
                "older": hit["older"],
                "outdated": hit["outdated"],
                "midi": ms,
            }
        )

    # Sort by adj_views descending and assign rank + percentile + 4 tiers (S/A/B/C)
    records.sort(key=lambda r: r["adj_views"], reverse=True)
    n_tot = len(records)
    for i, r in enumerate(records):
        pct = 1.0 - (i / max(n_tot - 1, 1))  # 1.0 = highest popularity, 0.0 = lowest
        r["rank_adj"] = i + 1
        r["pop_pct"] = round(pct, 4)
        if pct >= 0.85:
            tier = "S"  # Top 15% (~62 iconic tracks)
        elif pct >= 0.60:
            tier = "A"  # 60-85% (~104 beloved tracks)
        elif pct >= 0.30:
            tier = "B"  # 30-60% (~125 mid-tier tracks)
        else:
            tier = "C"  # Bottom 30% (~124 obscure/ambient tracks)
        r["tier"] = tier

    out = {
        "total_corpus_files": len(mid_files),
        "matched_files": len(records),
        "unmatched_files": unmatched,
        "tier_cutoffs": {
            "S": "top 15% by meme-discounted views",
            "A": "60-85th percentile",
            "B": "30-60th percentile",
            "C": "bottom 30%",
        },
        "songs": records,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Linked {len(records)}/{len(mid_files)} corpus files -> {OUT_PATH} (unmatched: {len(unmatched)})")
    if unmatched:
        print("Unmatched:", unmatched)

    # Print tier summary with musical statistics
    print("\nTier summary (adjusted views & musical density):")
    print(f"{'Tier':>4} {'Count':>5} {'MinViews':>10} {'MedViews':>10} {'MaxViews':>10} {'MedSlices':>10} {'MedNotes':>9} {'MedVoices':>9} {'Notes/Beat':>10}")
    for tier in ["S", "A", "B", "C"]:
        sub = [r for r in records if r["tier"] == tier]
        vs = sorted(r["adj_views"] for r in sub)
        ok = [r for r in sub if r["midi"].get("parse_ok")]
        sl = sorted(r["midi"]["slices_approx"] for r in ok)
        nt = sorted(r["midi"]["melodic_notes"] + r["midi"]["drum_notes"] for r in ok)
        vc = sorted(r["midi"]["voices"] for r in ok)
        npb = sorted(
            (r["midi"]["melodic_notes"] + r["midi"]["drum_notes"]) / max(r["midi"]["beats"], 1.0)
            for r in ok
        )
        mid = lambda arr: arr[len(arr) // 2] if arr else 0
        print(
            f"{tier:>4} {len(sub):>5} {vs[0]:>10,} {mid(vs):>10,} {vs[-1]:>10,} "
            f"{mid(sl):>10,} {mid(nt):>9,} {mid(vc):>9} {mid(npb):>10.2f}"
        )

    print("\nTop 20 tracks (adjusted):")
    for r in records[:20]:
        m = r["midi"]
        sl = m.get("slices_approx", -1)
        nt = m.get("melodic_notes", 0) + m.get("drum_notes", 0)
        tag = " [MEME-CAP]" if r["meme_discounted"] else ""
        print(f"  #{r['rank_adj']:3d} [{r['tier']}] {r['adj_views']:>9,} views  {r['title']:28s}  sl={sl:4d} nt={nt:5d} v={m.get('voices',0):2d}  ({r['file']}){tag}")

    print("\nBottom 10 tracks:")
    for r in records[-10:]:
        m = r["midi"]
        sl = m.get("slices_approx", -1)
        nt = m.get("melodic_notes", 0) + m.get("drum_notes", 0)
        print(f"  #{r['rank_adj']:3d} [{r['tier']}] {r['adj_views']:>9,} views  {r['title']:28s}  sl={sl:4d} nt={nt:5d} v={m.get('voices',0):2d}  ({r['file']})")


if __name__ == "__main__":
    main()
