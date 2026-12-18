#!/usr/bin/env python3
"""Summarize one or more SliceAr runs from ar-metrics.jsonl.

Usage:
    python3 tmp/rs-music/summ.py <run_dir_or_name> [...]
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def resolve(arg: str) -> str:
    if os.path.isdir(arg):
        return arg
    cand = os.path.join(HERE, "runs", arg)
    if os.path.isdir(cand):
        return cand
    return arg


def summarize_run(path: str):
    name = os.path.basename(os.path.normpath(path))
    mpath = os.path.join(path, "ar-metrics.jsonl")
    if not os.path.exists(mpath):
        print(f"{name:28s}  (no ar-metrics.jsonl)")
        return
    rows = []
    with open(mpath, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    if not rows:
        print(f"{name:28s}  (empty ar-metrics.jsonl)")
        return

    best = min(rows, key=lambda r: r.get("val_per_note", 1e9))
    last = rows[-1]
    vh = best.get("val_heads", {})
    vt = best.get("val_tiers_per_note", {})
    t0 = vt.get("tier_0")
    t0_s = f"{t0:6.3f}" if t0 is not None else "     -"

    print(
        f"{name:28s}  "
        f"last@e{last['epoch']:<2d}/it{last['step']:<5d} "
        f"v_nt={last['val_per_note']:6.3f} (best {best['val_per_note']:6.3f}@it{best['step']:<5d})  "
        f"tS={t0_s}  v_tot={best['val_loss']:6.4f}  "
        f"dt={vh.get('delta',{}).get('nll',0):5.3f} "
        f"v={vh.get('voice',{}).get('nll',0):5.3f} "
        f"p={vh.get('pitch',{}).get('nll',0):5.3f} "
        f"d={vh.get('dur',{}).get('nll',0):5.3f}  "
        f"min={last.get('elapsed_secs',0)/60:5.1f}"
    )


def main():
    if len(sys.argv) < 2:
        runs_dir = os.path.join(HERE, "runs")
        if os.path.isdir(runs_dir):
            args = sorted(
                os.path.join(runs_dir, d)
                for d in os.listdir(runs_dir)
                if os.path.isdir(os.path.join(runs_dir, d))
            )
        else:
            sys.exit(__doc__)
    else:
        args = [resolve(a) for a in sys.argv[1:]]

    for a in args:
        summarize_run(a)


if __name__ == "__main__":
    main()
