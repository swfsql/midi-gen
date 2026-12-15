#!/usr/bin/env python3
"""Score the checkpoint renders of a `SliceAr` run against its sample song and the corpus.

Each `ar-sample-e*-it*` directory holds five renders. This script reads them and prints one
table for each render kind, one row for each checkpoint.

Notes are melodic `(program, pitch)` onsets on the 24-PPQ beat-tick grid. Drum hits count
separately. The **ensemble** is the set of programs of the sample song (the `--song` file when
given, else `ground-truth.mid`).

Teacher-forced renders (`teacher-forced-greedy`, `teacher-forced-sampled`) keep the real
deltas, so each predicted note aligns with the ground truth at its exact tick:

  * `exact`: the same `(program, pitch)` sounds in the ground truth at that tick.
  * `inEnsWrongV`: the pitch sounds at that tick only on another program, and the predicted
    program is in the ensemble (a voice-binding error).
  * `outEns`: the predicted program is outside the ensemble.
  * `wrongP`: the pitch does not sound at that tick, on an ensemble program.
  * `recall`: the ground-truth notes that the render reproduces exactly.

Seeded renders (`seeded-greedy`, `seeded-sampled`) start from the first `sample_seed_slices`
slices of the song (from `ar-training_config.json`). The seed boundary in beat ticks comes from
the slice count of `ground-truth.mid`, with wait and overflow slices counted as `parse_smf`
counts them (an approximation: the meta events of the song are not read).

  * `streak`: onset groups after the seed that match the ground truth exactly, in a row.
  * `offEns`: post-seed notes on programs outside the ensemble.
  * `progs`: distinct programs after the seed.
  * `top4g`, `lcs`: the corpus song with the largest share of the post-seed pitch 4-grams, that
    share, and the in-order pitch overlap (LCS over the first 2x render length of that song,
    divided by the render length). Needs `--corpus`.

The seedless render (`seedless-sampled`):

  * `progs`, `mel`, `drum`: distinct programs, melodic notes and drum hits.
  * `medDelta`: the median gap between onset groups, in beat ticks.
  * `beats`: the beat span of the render.
  * `top4g`, `lcs`: as for the seeded renders, over the whole render.

The corpus parse reads `.mid` files with the parser of `midi_stat.py`. A file it cannot read is
skipped.

Usage
-----
    scripts/slice_eval.py ART                                   # every checkpoint of a run
    scripts/slice_eval.py ART --corpus CORPUS                   # also corpus 4-gram/LCS matches
    scripts/slice_eval.py ART --corpus CORPUS --song CORPUS/runescape-harmony.mid
    scripts/slice_eval.py ART --last 4                          # only the last 4 checkpoints
"""

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from midi_stat import parse  # noqa: E402

PPQ = 24
MAX_DELTA = 48  # `MAX_DELTA_TICKS`: a longer gap adds wait slices.
GRAM = 4


def notes(path):
    """Return `(melodic, drums)`: lists of `(tick, program, pitch)` and `(tick, key)` onsets."""
    div, evs = parse(path)
    prog = [0] * 16
    mel, drum = [], []
    for (a, ch, kind, key, _v) in evs:
        if kind == "prog":
            prog[ch] = key
        elif kind == "on":
            t = round(a * PPQ / div)
            if ch == 9:
                drum.append((t, key))
            else:
                mel.append((t, prog[ch], key))
    mel.sort()
    drum.sort()
    return mel, drum


def by_tick(mel):
    out = defaultdict(set)
    for (t, p, k) in mel:
        out[t].add((p, k))
    return out


def groups(mel, drum):
    """Return `[(tick, frozenset of onsets)]` in tick order, drums included."""
    out = defaultdict(set)
    for (t, p, k) in mel:
        out[t].add((p, k))
    for (t, k) in drum:
        out[t].add(("D", k))
    return [(t, frozenset(out[t])) for t in sorted(out)]


def seed_end_tick(gt_groups, seed_slices, max_events):
    """Return the first beat tick after `seed_slices` slices of the ground truth."""
    count, prev = 0, 0
    for (t, ev) in gt_groups:
        count += max(0, (t - prev - 1) // MAX_DELTA)
        count += max(1, -(-len(ev) // max_events))
        prev = t
        if count >= seed_slices:
            return t + 1
    return prev + 1


def pitch_tokens(mel):
    """Pitch tokens per tick, sorted by pitch and deduplicated (programs dropped)."""
    out = defaultdict(set)
    for (t, _p, k) in mel:
        out[t].add(k)
    return [k for t in sorted(out) for k in sorted(out[t])]


def grams(seq):
    return {tuple(seq[i:i + GRAM]) for i in range(len(seq) - GRAM + 1)}


def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b):
            cur[j + 1] = prev[j] + 1 if x == y else max(prev[j + 1], cur[j])
        prev = cur
    return prev[-1]


class Corpus:
    def __init__(self, root):
        self.songs = {}
        for f in sorted(os.listdir(root)):
            if not f.endswith(".mid"):
                continue
            try:
                self.songs[f] = pitch_tokens(notes(os.path.join(root, f))[0])
            except Exception:
                continue
        self.grams = {f: grams(s) for f, s in self.songs.items()}

    def top(self, mel):
        """Return `(song, 4-gram share, lcs share)` of the best 4-gram match, or `None`."""
        seq = pitch_tokens(mel)
        g = [tuple(seq[i:i + GRAM]) for i in range(len(seq) - GRAM + 1)]
        if not g:
            return None
        share, song = max((sum(x in self.grams[f] for x in g) / len(g), f) for f in self.songs)
        overlap = lcs(seq, self.songs[song][: 2 * len(seq)]) / len(seq)
        return song, share, overlap


def pct(x):
    return f"{100 * x:5.1f}%"


def score_tf(path, gt_tick, ens):
    mel, _ = notes(path)
    pred = by_tick(mel)
    last = max(pred) if pred else 0
    ex = wv = oe = wp = 0
    for t, ns in pred.items():
        g = gt_tick.get(t, set())
        gp = {k for (_p, k) in g}
        for (p, k) in ns:
            if (p, k) in g:
                ex += 1
            elif p not in ens:
                oe += 1
            elif k in gp:
                wv += 1
            else:
                wp += 1
    tot = max(ex + wv + oe + wp, 1)
    gtot = sum(len(v) for t, v in gt_tick.items() if t <= last)
    rec = sum(len(v & pred.get(t, set())) for t, v in gt_tick.items() if t <= last)
    return [str(tot), pct(ex / tot), pct(wv / tot), pct(oe / tot), pct(wp / tot), pct(rec / max(gtot, 1))]


def match_cols(corpus, mel):
    if corpus is None:
        return ["-", "-", "-"]
    top = corpus.top(mel)
    if top is None:
        return ["-", "-", "-"]
    song, share, overlap = top
    return [song.replace(".mid", "")[:28], pct(share), pct(overlap)]


def score_seeded(path, gt_groups, seed_tick, ens, corpus):
    mel, drum = notes(path)
    post_mel = [n for n in mel if n[0] >= seed_tick]
    gen = [g for g in groups(mel, drum) if g[0] >= seed_tick]
    ref = [g for g in gt_groups if g[0] >= seed_tick]
    streak = 0
    for a, b in zip(gen, ref):
        if a != b:
            break
        streak += 1
    off = sum(1 for (_t, p, _k) in post_mel if p not in ens)
    progs = len({p for (_t, p, _k) in post_mel})
    tot = max(len(post_mel), 1)
    return [str(len(post_mel)), str(streak), pct(off / tot), str(progs)] + match_cols(corpus, post_mel)


def score_seedless(path, corpus):
    mel, drum = notes(path)
    ticks = sorted({t for (t, _p, _k) in mel} | {t for (t, _k) in drum})
    gaps = sorted(b - a for a, b in zip(ticks, ticks[1:]))
    med = gaps[len(gaps) // 2] if gaps else 0
    span = (ticks[-1] - ticks[0]) / PPQ if ticks else 0.0
    progs = len({p for (_t, p, _k) in mel})
    return [str(progs), str(len(mel)), str(len(drum)), str(med), f"{span:5.1f}"] + match_cols(corpus, mel)


def table(title, header, rows):
    print(f"\n== {title}")
    cols = [header] + rows
    widths = [max(len(r[i]) for r in cols) for i in range(len(header))]
    for r in cols:
        print("  ".join(c.rjust(w) for c, w in zip(r, widths)))


def checkpoint_key(path):
    m = re.search(r"-e(\d+)-it(\d+)$", path)
    return (int(m.group(2)), int(m.group(1))) if m else (0, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("art", help="run directory (<artifacts>/<name>--NNN)")
    ap.add_argument("--corpus", help="corpus directory for the 4-gram and LCS match columns")
    ap.add_argument("--song", help="sample song .mid file that sets the ensemble")
    ap.add_argument("--last", type=int, default=0, help="score only the last N checkpoints")
    args = ap.parse_args()

    cfg_path = os.path.join(args.art, "ar-training_config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    seed_slices = cfg.get("sample_seed_slices", 32)
    max_events = cfg.get("slice", {}).get("max_events_per_slice", 12)

    gt_mel, gt_drum = notes(os.path.join(args.art, "ground-truth.mid"))
    gt_tick = by_tick(gt_mel)
    gt_groups = groups(gt_mel, gt_drum)
    seed_tick = seed_end_tick(gt_groups, seed_slices, max_events)
    ens_mel = notes(args.song)[0] if args.song else gt_mel
    ens = {p for (_t, p, _k) in ens_mel}
    corpus = Corpus(args.corpus) if args.corpus else None

    dirs = sorted(glob.glob(os.path.join(args.art, "ar-sample-e*-it*")), key=checkpoint_key)
    if args.last:
        dirs = dirs[-args.last:]
    print(f"ensemble: {len(ens)} programs {sorted(ens)}, seed ends at beat tick {seed_tick}")

    tf_head = ["checkpoint", "notes", "exact", "inEnsWrongV", "outEns", "wrongP", "recall"]
    sd_head = ["checkpoint", "notes", "streak", "offEns", "progs", "top4g song", "top4g", "lcs"]
    sl_head = ["checkpoint", "progs", "mel", "drum", "medDelta", "beats", "top4g song", "top4g", "lcs"]
    kinds = [
        ("teacher-forced-greedy", tf_head, lambda p: score_tf(p, gt_tick, ens)),
        ("teacher-forced-sampled", tf_head, lambda p: score_tf(p, gt_tick, ens)),
        ("seeded-greedy", sd_head, lambda p: score_seeded(p, gt_groups, seed_tick, ens, corpus)),
        ("seeded-sampled", sd_head, lambda p: score_seeded(p, gt_groups, seed_tick, ens, corpus)),
        ("seedless-sampled", sl_head, lambda p: score_seedless(p, corpus)),
    ]
    for kind, head, fn in kinds:
        rows = []
        for d in dirs:
            path = os.path.join(d, f"{kind}.mid")
            if os.path.exists(path):
                rows.append([os.path.basename(d).replace("ar-sample-", "")] + fn(path))
        if rows:
            table(kind, head, rows)


if __name__ == "__main__":
    main()
