#!/usr/bin/env python3
"""Generate a deterministic, tier-and-length stratified 24-song held-out validation split.

Keeps the top-8 most iconic RuneScape tracks (#1..#8) in training, holds out 4 Tier-S,
6 Tier-A, 7 Tier-B, 7 Tier-C songs (~5.8% of corpus) evenly spaced by length within each tier.
Writes tmp/rs-music/val_split.json and prints the list.
"""

import json
import os

ROOT = "/shared/projects/midi-gen"
STATS_PATH = os.path.join(ROOT, "tmp/rs-music/corpus_stats.json")
OUT_PATH = os.path.join(ROOT, "tmp/rs-music/val_split.json")

TIER_COUNTS = {"S": 4, "A": 6, "B": 7, "C": 7}


def main():
    d = json.load(open(STATS_PATH, "r", encoding="utf-8"))
    songs = [s for s in d["songs"] if s["midi"].get("parse_ok")]

    val = []
    for tier in ["S", "A", "B", "C"]:
        pool = [
            s
            for s in songs
            if s["tier"] == tier and not (tier == "S" and s["rank_adj"] <= 8)
        ]
        pool.sort(key=lambda s: (s["midi"]["slices_approx"], s["file"]))
        k = TIER_COUNTS[tier]
        idxs = [int((i + 0.5) * len(pool) / k) for i in range(k)]
        for idx in idxs:
            val.append(pool[idx])

    val_set = {s["file"] for s in val}
    train = [s for s in songs if s["file"] not in val_set]

    print(f"Stratified validation split ({len(val)} val / {len(train)} train, {100.0*len(val)/len(songs):.1f}%):")
    for s in val:
        m = s["midi"]
        tot_n = m["melodic_notes"] + m["drum_notes"]
        print(
            f"  [{s['tier']}] #{s['rank_adj']:3d} {s['adj_views']:>9,} views  "
            f"sl={m['slices_approx']:4d} nt={tot_n:5d} v={m['voices']:2d}  {s['file']}"
        )

    val_sl = sum(s["midi"]["slices_approx"] for s in val)
    tr_sl = sum(s["midi"]["slices_approx"] for s in train)
    print(f"\nVal slices:   {val_sl:,} ({100.0*val_sl/(val_sl+tr_sl):.1f}%)")
    print(f"Train slices: {tr_sl:,} ({100.0*tr_sl/(val_sl+tr_sl):.1f}%)")

    # Build tier map for all 415 songs: 0=S, 1=A, 2=B, 3=C
    tier_id = {"S": 0, "A": 1, "B": 2, "C": 3}
    song_tiers = {s["file"]: tier_id[s["tier"]] for s in d["songs"]}

    out = {
        "val_songs": [s["file"] for s in val],
        "val_details": [
            {
                "file": s["file"],
                "title": s["title"],
                "tier": s["tier"],
                "rank_adj": s["rank_adj"],
                "adj_views": s["adj_views"],
                "slices_approx": s["midi"]["slices_approx"],
            }
            for s in val
        ],
        "song_tiers": song_tiers,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
