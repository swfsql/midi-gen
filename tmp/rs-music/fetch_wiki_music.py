#!/usr/bin/env python3
"""Fetch OSRS Wiki 'Music' and 'List of music release dates' via MediaWiki API,
parse Members status, release date, and unlock hints, and enrich corpus_stats.json.
"""

import html
import json
import os
import re
import urllib.parse
import urllib.request

ROOT = "/shared/projects/midi-gen/tmp/rs-music"
STATS_PATH = os.path.join(ROOT, "corpus_stats.json")
OUT_ENRICHED = os.path.join(ROOT, "corpus_enriched.json")
HEADERS = {"User-Agent": "midi-gen-research/0.11 (local research script; polite API query)"}


def fetch_page_html(page: str) -> str:
    q = urllib.parse.urlencode({"action": "parse", "page": page, "prop": "text", "format": "json"})
    url = f"https://oldschool.runescape.wiki/api.php?{q}"
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["parse"]["text"]["*"]


def strip_tags(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def norm_compact(s: str) -> str:
    s = s.lower().strip()
    s = s.replace("'", "").replace("’", "").replace("&", "and")
    return re.sub(r"[^a-z0-9]", "", s)


def parse_music_table(page_html: str):
    """Parse rows of {{Music table}} -> {compact_title: {title, members, unlock, duration}}."""
    out = {}
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", page_html, flags=re.S)
    for row in rows:
        tds = re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)
        if len(tds) < 4:
            continue
        # Extract track title from first link or text
        title_txt = strip_tags(tds[0])
        if not title_txt:
            continue
        # Look for Members column (often contains 'Yes'/'No' or Members/Free-to-play icon alt/title)
        members = None
        for td in tds[1:]:
            if re.search(r'alt="Members"|title="Members"|\bYes\b', td, re.I):
                members = True
                break
            if re.search(r'alt="Free-to-play"|title="Free-to-play"|\bNo\b', td, re.I):
                members = False
                break
        unlock = strip_tags(tds[2]) if len(tds) > 2 else ""
        # Check last cols for duration mm:ss
        dur = ""
        for td in tds:
            m = re.search(r"\b(\d+:\d{2})\b", strip_tags(td))
            if m:
                dur = m.group(1)
        out[norm_compact(title_txt)] = {
            "wiki_title": title_txt,
            "members": members,
            "unlock": unlock,
            "wiki_duration": dur,
        }
    return out


def parse_release_dates(page_html: str):
    """Parse 'List of music release dates' -> {compact_title: {release_date, release_year, composer}}."""
    out = {}
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", page_html, flags=re.S)
    for row in rows:
        tds = re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)
        if len(tds) < 3:
            continue
        texts = [strip_tags(td) for td in tds]
        # Find date cell (e.g., '24 September 2002')
        date_str = ""
        year = None
        for t in texts:
            m = re.search(r"\b(20\d{2})\b", t)
            if m and re.search(r"(January|February|March|April|May|June|July|August|September|October|November|December)", t):
                date_str = t
                year = int(m.group(1))
                break
        if year is None:
            continue
        # Usually col 0 or 1 is track title
        title = texts[1] if texts[0].isdigit() else texts[0]
        if title:
            out[norm_compact(title)] = {
                "release_date": date_str,
                "release_year": year,
            }
    return out


def main():
    print("Fetching OSRS Wiki 'Music'...")
    music_html = fetch_page_html("Music")
    music_map = parse_music_table(music_html)
    print(f"Parsed {len(music_map)} tracks from Music table.")

    print("Fetching OSRS Wiki 'List of music release dates'...")
    rel_html = fetch_page_html("List of music release dates")
    rel_map = parse_release_dates(rel_html)
    print(f"Parsed {len(rel_map)} tracks from release dates table.")

    stats = json.load(open(STATS_PATH, "r", encoding="utf-8"))
    songs = stats["songs"]

    hit_m = 0
    hit_r = 0
    for s in songs:
        c = norm_compact(s["title"])
        wm = music_map.get(c)
        wr = rel_map.get(c)
        if wm:
            hit_m += 1
            s["members"] = wm["members"]
            s["unlock"] = wm["unlock"]
        else:
            s["members"] = None
            s["unlock"] = ""
        if wr:
            hit_r += 1
            s["release_date"] = wr["release_date"]
            s["release_year"] = wr["release_year"]
        else:
            s["release_date"] = ""
            s["release_year"] = None

    with open(OUT_ENRICHED, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Linked Members info: {hit_m}/{len(songs)}, Release date: {hit_r}/{len(songs)} -> {OUT_ENRICHED}")

    # Analyze F2P vs Members confounding!
    for label, pred in [
        ("F2P (members=False)", lambda s: s["members"] is False),
        ("Members (members=True)", lambda s: s["members"] is True),
        ("Unknown", lambda s: s["members"] is None),
    ]:
        sub = [s for s in songs if pred(s)]
        if not sub:
            continue
        vs = sorted(s["adj_views"] for s in sub)
        lr = sorted(s["like_rate"] for s in sub)
        ok = [s for s in sub if s["midi"].get("parse_ok")]
        npb = sorted(
            (s["midi"]["melodic_notes"] + s["midi"]["drum_notes"]) / max(s["midi"]["beats"], 1.0)
            for s in ok
        )
        tiers = {t: sum(1 for s in sub if s["tier"] == t) for t in ["S", "A", "B", "C"]}
        mid = lambda arr: arr[len(arr) // 2] if arr else 0
        print(
            f"\n{label}: n={len(sub)}  tiers={tiers}\n"
            f"  med_views={mid(vs):,}  med_like_rate={mid(lr)*100:.2f}%  med_notes/beat={mid(npb):.2f}"
        )

    # Analyze by release year!
    print("\nBy Release Year:")
    print(f"{'Year':>6} {'Count':>5} {'F2P':>4} {'Mem':>4} {'MedViews':>10} {'MedSlices':>10} {'Notes/Beat':>10}")
    years = sorted({s["release_year"] for s in songs if s["release_year"] is not None})
    for y in years:
        sub = [s for s in songs if s["release_year"] == y]
        vs = sorted(s["adj_views"] for s in sub)
        ok = [s for s in sub if s["midi"].get("parse_ok")]
        sl = sorted(s["midi"]["slices_approx"] for s in ok)
        npb = sorted(
            (s["midi"]["melodic_notes"] + s["midi"]["drum_notes"]) / max(s["midi"]["beats"], 1.0)
            for s in ok
        )
        f2p = sum(1 for s in sub if s["members"] is False)
        mem = sum(1 for s in sub if s["members"] is True)
        mid = lambda arr: arr[len(arr) // 2] if arr else 0
        print(f"{y:>6} {len(sub):>5} {f2p:>4} {mem:>4} {mid(vs):>10,} {mid(sl):>10,} {mid(npb):>10.2f}")

    # Top 15 Members-only tracks!
    mem_top = sorted([s for s in songs if s["members"] is True], key=lambda s: s["adj_views"], reverse=True)[:15]
    print("\nTop 15 Members-only tracks:")
    for i, s in enumerate(mem_top, 1):
        print(f"  #{i:2d} [{s['tier']}] {s['adj_views']:>8,} views  like={s['like_rate']*100:.2f}%  yr={s['release_year']}  {s['title']}")


if __name__ == "__main__":
    main()
