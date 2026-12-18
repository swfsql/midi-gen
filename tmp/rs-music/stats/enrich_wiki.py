#!/usr/bin/env python3
"""Enrich the 415-song RuneScape MIDI corpus from official OSRS Wiki & RS Wiki MediaWiki APIs,
compute de-confounded popularity/quality scores and tiers, extract style/mood & region tags,
and write corpus_metadata.json and deconfounded_split.json under tmp/rs-music/stats/.
"""

import argparse
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
from collections import Counter

ROOT = "/shared/projects/midi-gen/tmp/rs-music"
STATS_DIR = os.path.join(ROOT, "stats")
CORPUS_PATH = os.path.join(ROOT, "corpus_enriched.json")
VAL_SPLIT_PATH = os.path.join(ROOT, "val_split.json")
CACHE_PATH = os.path.join(STATS_DIR, "wiki_pages_cache.json")
OUT_META_PATH = os.path.join(STATS_DIR, "corpus_metadata.json")
OUT_SPLIT_PATH = os.path.join(STATS_DIR, "deconfounded_split.json")

OSRS_API = "https://oldschool.runescape.wiki/api.php"
RS_API = "https://runescape.wiki/api.php"
HEADERS = {"User-Agent": "midi-gen-corpus-research/0.12 (research script; batched <=50)"}

# Verified canonical OSRS Wiki page overrides for the 11 corpus tracks whose titles
# were renamed, misspelled in the 2006 MIDI dump, or disambiguated differently.
MANUAL_TITLE_MAP = {
    "Duel Arena": "The Emir's Arena",
    "Gnome Theme": "Dwarf Theme",
    "Wolf Mountain": "Wild Isle",
    "Gnome": "Goblin Village (music track)",
    "Ground Scape": "Scape Ground",
    "Chef Surprize": "Chef Surprise",
    "Etcetera": "Etceteria (music track)",
    "Cave of the Beasts": "Cave of Beasts",
    "Hypnotized": "Hypnotised",
    "Spirits of Elid": "Spirits of the Elid (music track)",
    "Davy Jones's Locker": "Davy Jones' Locker",
}

# Verified OSRS membership switches (and Classic-mode boundary edge notes) extracted from
# Trivia & Update/Subject changes sections across all 414 unique wiki pages.
MEMBERSHIP_SWITCH_NOTES = {
    "Background": (
        True,
        "Members -> F2P (20 Feb 2006, Candlelight random event) -> Members-only (1 Mar 2018, event discontinued).",
    ),
    "Egypt": (
        True,
        "F2P (Shantay Pass) -> Members-only (28 Apr 2021, shuffling update) -> F2P in Classic mode only (26 May 2021).",
    ),
    "Gaol": (
        True,
        "F2P-accessible (north of Wilderness Bandit Camp, 15 Mar 2004) -> Members-only (28 Apr 2021, replaced by Wilderness genre).",
    ),
    "Horizon": (
        True,
        "Members-only at launch (15 Mar 2004, Taverley) -> F2P-accessible (4 Jul 2006, added to Bee keeper random event; also Classic Taverley gate edge).",
    ),
    "Into the Abyss": (
        True,
        "Members-only at launch (13 Jun 2005) -> F2P-accessible (Lost and Found random event) -> Members-only (random event removed in OSRS).",
    ),
    "Legion": (
        True,
        "F2P-accessible (Wilderness Bandit Camp, 15 Mar 2004) -> Members-only (28 Apr 2021, replaced by Wilderness genre).",
    ),
    "Parade": (
        True,
        "F2P at launch (Silvarea / Lumber Yard / Jolly Boar Inn, 15 Mar 2004) -> Members-only (Grand Exchange update moved Doorways over the F2P area).",
    ),
    "Regal": (
        True,
        "Members-only at launch (15 Mar 2004, Rogues' Castle) -> F2P (28 Apr 2021, added to Wilderness music genre).",
    ),
    "Sad Meadow": (
        True,
        "F2P-accessible at launch (15 Mar 2004, Frozen Waste Plateau) -> Members-only (replaced by Deep Wildy at Frozen Waste Plateau).",
    ),
    "Splendour": (
        False,
        "F2P-unlockable only via Classic-mode map boundary east of Taverley wall (Infobox lists Members=No).",
    ),
}

TAG_RULES = {
    "misthalin": r"\b(lumbridge|varrock|draynor|edgeville|barbarian village|silvarea|wizards'? tower|paterdomus|dig ?site|stronghold of security|vault of war)\b",
    "asgarnia": r"\b(falador|taverley|burthorpe|rimmington|port sarim|mudskipper|ice mountain|dwarven mine|asgarnia|heroes'? guild|craft(?:ing)? guild|chaos temple|entrana|white wolf|goblin village|rogues'? den|mole hole|giant mole)\b",
    "kandarin": r"\b(ardougne|catherby|camelot|seers|yanille|tree gnome|gnome|grand tree|mcgrubor|legends'? guild|fishing guild|baxtorian|waterfall|witchaven|hemenster|observatory|khazard|fight arena|barbarian outpost|barbarian assault|piscatoris|eagles'? peak|castle wars|feldip|chompy|gu'tanoth|skavid|elemental workshop|temple of ikov|warriors'? guild|champions'? challenge|hazelmere)\b",
    "wilderness": r"\b(wilderness|wildy|deep wild|dark warriors|lava maze|rogues'? castle|bandit camp.*wild|mage arena|ferox|forinthry|king black dragon)\b",
    "karamja": r"\b(karamja|brimhaven|shilo|musa point|crandor|tai bwo|kharazi|marim|ape atoll|tzhaar|mor ul rek|fight cave|fight pit)\b",
    "desert": r"\b(kharidian|al kharid|desert|sophanem|menaphos|pollnivneach|nardah|uzer|kalphite|shantay|pyramid|pharaoh|duel arena|emir'?s arena|smoke dungeon|shadow of the storm)\b",
    "morytania": r"\b(morytania|canifis|mort ?myre|phasmatys|ectofuntus|fenkenstrain|slayer tower|burgh de rott|meiyerditch|darkmeyer|barrows|mort'ton|haunted mine|experiment)\b",
    "fremennik": r"\b(fremennik|rellekka|miscellania|etceteria|waterbirth|dagannoth|keldagrim|lunar isle|pirates'? cove|neitiznot|jatizso|troll|mountain daughter|mountain camp|death plateau)\b",
    "elf_lands": r"\b(tirannwn|isafdar|lletya|prifddinas|underground pass|iban|arandar|elven|elf|mourners|temple of light)\b",
    "islands_pirate": r"\b(braindeath|mos le'harmless|harmony island|dragontooth|tutorial island|void knights|pest control|isle of souls|fishing platform|trawler|pirate|ship|galleon|cabin fever)\b",
    "otherworld_altar": r"\b(zanaris|fairy|cosmic plane|gorak|abyss|rune essence|mind altar|air altar|water altar|earth altar|fire altar|body altar|chaos altar|nature altar|law altar|cosmic altar|culinaromancer|chasm of tears|tears of guthix)\b",
    "dungeon_cave": r"\b(dungeon|cave|cavern|mine|sewer|crypt|tomb|barrow|catacomb|tunnel|abyss|underground|underneath|cellar|lair|chasm|pit|grotto|tower|stronghold|vault|workshop|temple)\b",
    "city_town": r"\b(lumbridge|varrock|falador|ardougne|catherby|camelot|seers|yanille|draynor|edgeville|al kharid|rellekka|canifis|phasmatys|keldagrim|burthorpe|taverley|nardah|pollnivneach|sophanem|shilo|brimhaven|rimmington|port sarim|miscellania|etceteria|lletya|zanaris)\b",
    "minigame": r"\b(minigame|castle wars|pest control|mage training arena|mage arena|duel arena|emir'?s arena|barbarian assault|fight cave|fight pit|trouble brewing|gnomeball|fishing trawler|tears of guthix|shades of mort|rat pits|rogues'? den|brimhaven agility|temple trekking|champions'? challenge|warriors'? guild)\b",
    "boss_combat": r"\b(boss|kalphite queen|dagannoth|jad|tzhaar|barrows|fight|battle|combat|arena|slayer|dragon|demon|mole|giant mole|iban|showdown|warriors'? guild|champion|king black dragon)\b",
    "holiday_event": r"\b(christmas|halloween|easter|holiday|birthday|anniversary|random event|mime|maze|pinball|evil bob|pheasant|frog|quizmaster|drill demon|bee keeper|prison pete|freaky forester)\b",
    "login_auto": r"\b(unlocks automatically|login screen|title screen|tutorial island)\b",
}


def api_get(base: str, params: dict) -> dict:
    url = f"{base}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def get_cat(base: str, cat: str) -> list[str]:
    out = []
    cmcont = None
    while True:
        params = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": cat,
            "cmlimit": "500",
            "format": "json",
        }
        if cmcont:
            params["cmcontinue"] = cmcont
        d = api_get(base, params)
        out.extend([x["title"] for x in d["query"]["categorymembers"] if x["ns"] == 0])
        if "continue" in d:
            cmcont = d["continue"]["cmcontinue"]
        else:
            break
    return out


def norm_title(s: str) -> str:
    s = re.sub(r"\s*\(music track\)$", "", s, flags=re.I)
    s = s.lower().strip()
    s = s.replace("'", "").replace("’", "").replace("&", "and")
    return re.sub(r"[^a-z0-9]", "", s)


def fetch_batches(base: str, titles: list[str]) -> dict[str, dict]:
    pages_by_req = {}
    for i in range(0, len(titles), 50):
        batch = titles[i : i + 50]
        d = api_get(
            base,
            {
                "action": "query",
                "titles": "|".join(batch),
                "prop": "revisions|categories",
                "rvprop": "content",
                "rvslots": "main",
                "redirects": "1",
                "cllimit": "max",
                "format": "json",
                "formatversion": "2",
            },
        )
        q = d.get("query", {})
        redir_map = {r["from"]: r["to"] for r in q.get("redirects", [])}
        norm_map = {r["from"]: r["to"] for r in q.get("normalized", [])}
        by_actual = {p["title"]: p for p in q.get("pages", [])}
        for req_t in batch:
            t = norm_map.get(req_t, req_t)
            t = redir_map.get(t, t)
            if t in by_actual:
                pages_by_req[req_t] = by_actual[t]
        time.sleep(0.2)
    return pages_by_req


def fetch_or_load_cache(songs: list[dict], force_refresh: bool = False) -> dict:
    if os.path.exists(CACHE_PATH) and not force_refresh:
        return json.load(open(CACHE_PATH, "r", encoding="utf-8"))

    wiki_tracks = get_cat(OSRS_API, "Category:Music tracks") + get_cat(
        OSRS_API, "Category:Unlisted music tracks"
    )
    tmap = {}
    for t in wiki_tracks:
        tmap.setdefault(norm_title(t), t)

    song_to_wiki = {}
    for s in songs:
        wt = MANUAL_TITLE_MAP.get(s["title"]) or tmap.get(norm_title(s["title"]))
        if not wt:
            raise RuntimeError(f"Unmatched title on OSRS Wiki: {s['title']}")
        song_to_wiki[s["file"]] = wt

    unique_titles = sorted(set(song_to_wiki.values()))
    pages_raw = fetch_batches(OSRS_API, unique_titles)

    # Fallback to runescape.wiki only if any page is missing or lacks Infobox Music
    fallback_needed = [
        t
        for t, p in pages_raw.items()
        if p.get("missing") or "infobox music" not in p["revisions"][0]["slots"]["main"]["content"].lower()
    ]
    if fallback_needed:
        rs_raw = fetch_batches(RS_API, fallback_needed)
        for t, p in rs_raw.items():
            if not p.get("missing"):
                pages_raw[t] = p

    cache = {
        "song_to_wiki": song_to_wiki,
        "pages": {
            t: {
                "title": p.get("title"),
                "missing": p.get("missing", False),
                "wikitext": p["revisions"][0]["slots"]["main"]["content"] if not p.get("missing") else "",
                "categories": [c["title"] for c in p.get("categories", [])],
            }
            for t, p in pages_raw.items()
        },
    }
    os.makedirs(STATS_DIR, exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)
    return cache


def extract_infobox(wt: str) -> dict[str, str]:
    idx = wt.lower().find("{{infobox music")
    if idx == -1:
        return {}
    depth = 0
    end = len(wt)
    i = idx
    while i < len(wt) - 1:
        if wt[i : i + 2] == "{{":
            depth += 1
            i += 2
            continue
        if wt[i : i + 2] == "}}":
            depth -= 1
            i += 2
            if depth == 0:
                end = i
                break
            continue
        i += 1
    block = wt[idx:end]
    fields = {}
    cur_k = None
    cur_v = []
    d = 0
    for line in block.splitlines()[1:]:
        m = re.match(r"^\s*\|\s*([a-zA-Z0-9_]+)\s*=\s*(.*)$", line)
        if m and d == 0:
            if cur_k is not None:
                fields[cur_k] = "\n".join(cur_v).strip()
            cur_k = m.group(1).lower()
            cur_v = [m.group(2)]
        else:
            if cur_k is not None:
                cur_v.append(line)
        d += line.count("{{") - line.count("}}")
        if d < 0:
            d = 0
    if cur_k is not None:
        fields[cur_k] = "\n".join(cur_v).strip()
    return fields


def clean_wiki(s: str) -> str:
    s = re.sub(r"<ref[^>]*>.*?</ref>", "", s, flags=re.S)
    s = re.sub(r"<ref[^/>]*/?>", "", s)
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\{\{[^}]+\}\}", "", s)
    s = re.sub(r"''+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def classify_style(name: str, loc: str, hint: str, event: str, album: str, bpm: int, drum_frac: float) -> str:
    loc_clean = re.sub(r"\bmage training arena\b", "mage training", loc.lower())
    hint_clean = re.sub(r"\bmage training arena\b", "mage training", hint.lower())
    struct = f"{name} | {loc_clean} | {hint_clean} | {event}".lower()

    # Check explicit holiday/regional festive themes before generic fast-BPM combat fallback
    is_explicit_holiday = bool(
        re.search(
            r"\b(christmas|halloween|easter|santa|bunnies|mime|pinball|frog|pheasant|quizmaster|trouble brewing|chompy|rum ba)\b",
            struct,
        )
    )
    if (
        ("combat classics" in album.lower() and bpm >= 100)
        or re.search(
            r"\b(attack \d|combat|battle|boss|warriors'? guild|castle wars|duel|emir's arena|fight|jad|tzhaar|kalphite|dagannoth|showdown|barbarianism|champion|pest control|army|legion|dogs of war|crystal sword|title fight|monster melee|corporal|ready for battle|sigmund|rage|wrath|in the pits|barbarian assault|bandit camp|rogues'? castle)\b",
            struct,
        )
        or (not is_explicit_holiday and bpm >= 145 and drum_frac >= 0.14)
    ):
        return "upbeat_combat"

    if re.search(
        r"\b(dungeon|cave|cavern|wilderness|morytania|canifis|phasmatys|mort myre|meiyerditch|burgh de rott|crypt|tomb|barrow|haunted|spooky|scared|dark|shadow|underground|abyss|sewer|cellar|dwarven mine|catacomb|tunnel|dead|undead|vampyre|cursed|stagnant|claustrophobia|lonesome|melancholy|sad|gaol|fear|tremble|lair|mausoleum|sarcophagus|pharaoh|subterranea|fenkenstrain|malady|night of the)\b",
        struct,
    ):
        return "ambient_dungeon"

    if is_explicit_holiday or re.search(
        r"\b(desert|kharidian|al kharid|arabian|egypt|mirage|nardah|sophanem|karamja|jungle|tribal|aztec|reggae|pirate|shanty|high seas|galleon|trawler|braindeath|mos le'harmless|dragontooth|fremennik|rellekka|miscellania|etceteria|keldagrim|lunar|elven|elf|tirannwn|lletya|isafdar|gnome|fairy|zanaris|holiday|baroque)\b",
        struct,
    ):
        return "exotic_folk_festive"

    return "classic_melodic"


def median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="Re-fetch from MediaWiki API instead of cache")
    args = parser.parse_args()

    os.makedirs(STATS_DIR, exist_ok=True)
    corpus_raw = json.load(open(CORPUS_PATH, "r", encoding="utf-8"))
    val_split = json.load(open(VAL_SPLIT_PATH, "r", encoding="utf-8"))
    songs = corpus_raw["songs"]

    cache = fetch_or_load_cache(songs, force_refresh=args.refresh)

    enriched_songs = []
    for s in songs:
        wkey = cache["song_to_wiki"][s["file"]]
        p = cache["pages"][wkey]
        wt = p["wikitext"]
        ib = extract_infobox(wt)

        wiki_title = p["title"]
        wiki_name = clean_wiki(ib.get("name", wiki_title))
        members = ib.get("members", "").strip().lower() == "yes"
        release_date = clean_wiki(ib.get("release", ""))
        ym = re.search(r"\b(20\d{2})\b", release_date)
        release_year = int(ym.group(1)) if ym else None
        composer = clean_wiki(ib.get("composer", ""))
        quest = clean_wiki(ib.get("quest", ""))
        location = clean_wiki(ib.get("location", ""))
        hint = clean_wiki(ib.get("hint", ""))
        unlockdetail = clean_wiki(ib.get("unlockdetail", ""))
        unlock = unlockdetail or hint or location
        event = clean_wiki(ib.get("event", ""))
        album = clean_wiki(ib.get("album", ""))
        tempo_str = clean_wiki(ib.get("tempo", ""))
        bm = re.search(r"(\d+)", tempo_str)
        tempo_bpm = int(bm.group(1)) if bm else None
        time_signature = clean_wiki(ib.get("signature", "")) or None
        instruments = [x.strip() for x in clean_wiki(ib.get("instruments", "")).split(",") if x.strip()]
        wiki_duration = clean_wiki(ib.get("duration", ""))
        update_name = clean_wiki(ib.get("update", ""))

        # Membership switch tracking
        sw_info = MEMBERSHIP_SWITCH_NOTES.get(wiki_name) or MEMBERSHIP_SWITCH_NOTES.get(wiki_title)
        if sw_info:
            membership_switched, membership_note = sw_info
        else:
            membership_switched, membership_note = False, ""

        # Multi-label region/category tags
        intro = clean_wiki(wt.split("==")[0])
        blob = f"{s['title']} | {wiki_name} | {location} | {hint} | {unlockdetail} | {quest} | {event} | {intro[:400]}".lower()
        tags = []
        if quest.lower() not in ("no", "n/a", ""):
            tags.append("quest")
        if "combat classics" in album.lower():
            tags.append("boss_combat")
        for tag, pat in TAG_RULES.items():
            if re.search(pat, blob) and tag not in tags:
                tags.append(tag)

        # MIDI derived metrics
        m = s["midi"]
        ok = bool(m.get("parse_ok"))
        tot_notes = (m["melodic_notes"] + m["drum_notes"]) if ok else None
        notes_per_beat = round(tot_notes / max(m["beats"], 1.0), 3) if ok else None
        drum_frac = round(m["drum_notes"] / max(tot_notes, 1), 4) if ok else 0.0

        style_mood = classify_style(
            wiki_name, location, hint, event, album, tempo_bpm or 110, drum_frac
        )

        # Meme-discount on like_rate as well (Sea Shanty 2 had 1.68% viral meme likes; cap at 0.90%)
        eff_like_rate = min(s["like_rate"], 0.0090) if s.get("meme_discounted") else s["like_rate"]
        comments_per_view = round(s["comments"] / max(s["views"], 1), 6)

        is_dup_midi = s["file"] == "runescape-nightwalk.mid"

        enriched_songs.append(
            {
                "file": s["file"],
                "title": s["title"],
                "wiki_title": wiki_title,
                "wiki_name": wiki_name,
                "is_duplicate_midi_of": "runescape-lightwalk.mid" if is_dup_midi else None,
                "views": s["views"],
                "adj_views": s["adj_views"],
                "meme_discounted": s["meme_discounted"],
                "views_per_year": s["views_per_year"],
                "likes": s["likes"],
                "comments": s["comments"],
                "like_rate": s["like_rate"],
                "adj_like_rate": round(eff_like_rate, 5),
                "comments_per_view": comments_per_view,
                "age": s["age"],
                "age_years": s["age_years"],
                "duration": s["duration"],
                "wiki_duration": wiki_duration,
                "older": s["older"],
                "outdated": s["outdated"],
                "midi": s["midi"],
                "total_notes": tot_notes,
                "notes_per_beat": notes_per_beat,
                "drum_frac": drum_frac if ok else None,
                "old_rank_adj": s["rank_adj"],
                "old_pop_pct": s["pop_pct"],
                "old_tier": s["tier"],
                "members": members,
                "membership_switched": membership_switched,
                "membership_note": membership_note,
                "release_date": release_date,
                "release_year": release_year,
                "is_rs2_launch": ("15 march 2004" in release_date.lower()),
                "update": update_name,
                "composer": composer,
                "quest": quest,
                "is_quest": quest.lower() not in ("no", "n/a", ""),
                "location": location,
                "hint": hint,
                "unlock": unlock,
                "album": album,
                "tempo_bpm": tempo_bpm,
                "time_signature": time_signature,
                "instruments": instruments,
                "tags": tags,
                "style_mood": style_mood,
            }
        )

    # Compute de-confounded popularity/quality score:
    # 0.70 * within-membership-group percentile(adj_views) + 0.30 * corpus percentile(adj_like_rate)
    for grp in [False, True]:
        sub = sorted(
            [x for x in enriched_songs if x["members"] == grp],
            key=lambda x: (x["adj_views"], x["adj_like_rate"], x["file"]),
        )
        for idx, x in enumerate(sub):
            x["pct_views_within_membership"] = round((idx + 0.5) / len(sub), 6)

    by_lr = sorted(
        enriched_songs, key=lambda x: (x["adj_like_rate"], x["adj_views"], x["file"])
    )
    for idx, x in enumerate(by_lr):
        x["pct_like_rate"] = round((idx + 0.5) / len(by_lr), 6)

    for x in enriched_songs:
        x["deconf_score"] = round(
            0.70 * x["pct_views_within_membership"] + 0.30 * x["pct_like_rate"], 6
        )

    ranked = sorted(
        enriched_songs, key=lambda x: (-x["deconf_score"], -x["adj_views"], x["file"])
    )
    tier_id_map = {"S": 0, "A": 1, "B": 2, "C": 3}
    for idx, x in enumerate(ranked):
        x["deconf_rank"] = idx + 1
        # Keep exact 15% / 25% / 30% / 30% split (63 / 103 / 124 / 125)
        if idx < 63:
            t = "S"
        elif idx < 166:
            t = "A"
        elif idx < 290:
            t = "B"
        else:
            t = "C"
        x["deconf_tier"] = t
        x["deconf_tier_id"] = tier_id_map[t]

    # Write corpus_metadata.json (ordered by deconf_rank)
    meta_out = {
        "total_corpus_files": len(ranked),
        "unique_wiki_pages": len(cache["pages"]),
        "duplicate_midi_note": "runescape-nightwalk.mid is a byte/content-identical duplicate MIDI of runescape-lightwalk.mid (Lightwalk).",
        "scoring_formula": {
            "description": "0.70 * within_membership_view_percentile(adj_views) + 0.30 * corpus_like_rate_percentile(adj_like_rate)",
            "meme_discount": "Sea Shanty 2 views capped at 200,000 & like_rate capped at 0.0090; Sea Shanty views capped at 150,000.",
            "tier_cutoffs": {
                "0_S": "top 15% (ranks 1..63, n=63)",
                "1_A": "60-85th percentile (ranks 64..166, n=103)",
                "2_B": "30-60th percentile (ranks 167..290, n=124)",
                "3_C": "bottom 30% (ranks 291..415, n=125)",
            },
        },
        "coverage": {
            "members": sum(1 for x in ranked if x["members"] is not None),
            "release_date": sum(1 for x in ranked if bool(x["release_date"])),
            "release_year": sum(1 for x in ranked if x["release_year"] is not None),
            "composer": sum(1 for x in ranked if bool(x["composer"])),
            "unlock": sum(1 for x in ranked if bool(x["unlock"])),
            "tempo_bpm": sum(1 for x in ranked if x["tempo_bpm"] is not None),
            "time_signature": sum(1 for x in ranked if x["time_signature"] is not None),
            "tags_nonempty": sum(1 for x in ranked if len(x["tags"]) > 0),
            "style_mood": sum(1 for x in ranked if bool(x["style_mood"])),
        },
        "songs": ranked,
    }
    with open(OUT_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)

    # Build deconfounded_split.json preserving val_songs unchanged from val_split.json
    by_file = {x["file"]: x for x in ranked}
    val_songs = list(val_split["val_songs"])
    val_set = set(val_songs)
    train_songs = [x for x in ranked if x["file"] not in val_set]
    val_objs = [by_file[fn] for fn in val_songs]

    def tier_stats(sub):
        out = {}
        for t in ["S", "A", "B", "C"]:
            tsub = [x for x in sub if x["deconf_tier"] == t]
            ok = [x for x in tsub if x["midi"].get("parse_ok")]
            out[t] = {
                "count": len(tsub),
                "f2p": sum(1 for x in tsub if not x["members"]),
                "members": sum(1 for x in tsub if x["members"]),
                "median_adj_views": int(median([x["adj_views"] for x in tsub])),
                "median_like_rate": round(median([x["like_rate"] for x in tsub]), 5),
                "median_slices": int(median([x["midi"]["slices_approx"] for x in ok])) if ok else 0,
                "median_notes_per_beat": round(median([x["notes_per_beat"] for x in ok]), 2) if ok else 0.0,
            }
        return out

    split_out = {
        "source_val_split": VAL_SPLIT_PATH,
        "val_songs": val_songs,
        "val_details": [
            {
                "file": x["file"],
                "title": x["title"],
                "wiki_name": x["wiki_name"],
                "tier": x["deconf_tier"],
                "tier_id": x["deconf_tier_id"],
                "old_tier": x["old_tier"],
                "deconf_rank": x["deconf_rank"],
                "deconf_score": x["deconf_score"],
                "members": x["members"],
                "release_year": x["release_year"],
                "style_mood": x["style_mood"],
                "adj_views": x["adj_views"],
                "like_rate": x["like_rate"],
                "slices_approx": x["midi"].get("slices_approx"),
            }
            for x in val_objs
        ],
        "song_tiers": {x["file"]: x["deconf_tier_id"] for x in ranked},
        "tier_distribution": {
            "overall": tier_stats(ranked),
            "train": tier_stats(train_songs),
            "val": tier_stats(val_objs),
            "val_counts": dict(Counter(x["deconf_tier"] for x in val_objs)),
            "train_counts": dict(Counter(x["deconf_tier"] for x in train_songs)),
        },
    }
    with open(OUT_SPLIT_PATH, "w", encoding="utf-8") as f:
        json.dump(split_out, f, indent=2)

    print(f"Wrote {OUT_META_PATH} ({len(ranked)} songs)")
    print(f"Wrote {OUT_SPLIT_PATH} (val={len(val_songs)}, train={len(train_songs)})")
    print("Coverage:", meta_out["coverage"])
    print("Val tier counts:", split_out["tier_distribution"]["val_counts"])


if __name__ == "__main__":
    main()
