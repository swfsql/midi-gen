#!/usr/bin/env python3
"""Does the model still know which lane is which? (`BACKLOG.md` open item 1.)

⚠ Unlike the rest of `scripts/`, this one **requires numpy** — it works on whole logit
tensors rather than a handful of scalars, which pure Python cannot carry.

Reads the dump written by `midi-gen --lane-diag` (see
`auto_regressive::generation::lane_diag`): `logits.npy`, `targets.npy`, `octave_cond.npy`,
`member_cond.npy`, `meta.json`, all for one teacher-forced span of the fixed sample song.

THE CHAIN CORRECTION IS NOT OPTIONAL. The rim emits the octave and member segments as the
chain's first factor only; the second factor is finished by a correction selected by the
first factor's outcome (the target here, as in training). That correction is where the
REGISTER decision lives — reading an octave argmax off the raw segment scores the octave
marginal and reads ~53% where the model's real accuracy is 100%. Every decode below applies
it, exactly as `regression_loss` and the sampler do.

    scripts/lane_diag.py /shared/artifacts/HAR-034/lane-diag
    scripts/lane_diag.py /shared/artifacts/HAR-034/lane-diag --model /shared/artifacts/HAR-034/ar-model.bpk

THE SPAN IS TEACHER-FORCED, so it measures the per-tick distribution, NOT the audible
collapse. "Lane A's melody migrating onto lane B" is heard in the free run; teacher-forcing
hands every lane its own correct input every tick, so no lane can drift into another's part
no matter how confused the readout is. Lane-confused here means the readout is at fault;
clean here but collapsed in the free run means the distribution is fine and the collapse is a
feedback effect — a different bug with a different fix.

Three measurements, in order of how directly they answer the question.

1. IDENTICAL-INPUT PAIRS — the clean one.
   Output tick `t` is predicted from input tick `t-1`. Everything memoryless in the model
   (the structural copy `β ⊙ logit_view(io)`, the silence gate) is a function of that lane's
   own input row, so two lanes whose input rows are *byte-identical* share those terms
   exactly. Any difference left in their output logits therefore comes only from their
   queries. Resting lanes with no instrument are abundant (~26% of lane slots never sound),
   so the population is large and free.

   Read it as: `mean |Δgate|` near 0 means the model literally cannot tell those lanes apart,
   which is both "pops appear on every silent lane at once" and "lanes collapse into one".

2. CROSS-LANE ASSIGNMENT — the behavioural one.
   `S[p, t]` = joint-correct rate of predicted lane `p` scored against target lane `t`, over
   the ticks where target lane `t` changes. If the model has committed to per-lane roles the
   diagonal dominates every row and column. The drum lane is excluded: its io speaks a
   different key language (flat `DRUM_KEYS` vs pitch class × octave), so cross terms with it
   are meaningless rather than informative.

3. RAW CROSS-LANE LOGIT COHERENCE — context only.
   Includes the copy term, which is lane-specific by construction and so *understates*
   collapse. Reported before and after removing each tick's cross-lane mean.

4. STATIC READ-MAP COHERENCE (with `--model`) — the mechanism, from the weights alone.
   The shared-energy fraction of `lane_addr_out` across the 15 non-drum lanes.
"""

import json
import sys
import os

import numpy as np


def load(dump_dir):
    with open(os.path.join(dump_dir, "meta.json")) as f:
        meta = json.load(f)
    logits = np.load(os.path.join(dump_dir, "logits.npy"))
    targets = np.load(os.path.join(dump_dir, "targets.npy"))
    oct_cond = np.load(os.path.join(dump_dir, "octave_cond.npy"))
    mem_cond = np.load(os.path.join(dump_dir, "member_cond.npy"))
    t, lanes, io_dim = logits.shape
    assert targets.shape == logits.shape, (logits.shape, targets.shape)
    assert (t, lanes, io_dim) == (meta["ticks"], meta["lanes"], meta["io_dim"])
    assert oct_cond.shape == (t, lanes, meta["fingers"], meta["key_pc_bins"],
                              meta["key_octave_bins"]), oct_cond.shape
    assert mem_cond.shape == (t, lanes, meta["instrument_group_bins"],
                              meta["instrument_member_bins"]), mem_cond.shape
    return meta, logits, targets, oct_cond, mem_cond


def segments(meta):
    """Offsets of the io row's five segments, per `IoConfig::split`."""
    f, w = meta["fingers"], meta["finger_width"]
    note_on = f * w
    restrike = note_on + f
    group = restrike + meta["instrument_group_bins"]
    member = group + meta["instrument_member_bins"]
    return dict(note_on=note_on, restrike=restrike, group=group, member=member)


def gate_cols(meta):
    """Column index of each finger's gate logit (column 0 of its block)."""
    f, w = meta["fingers"], meta["finger_width"]
    return np.arange(f) * w


def decode_symbols(rows, meta, drum, oct_cond=None, sel_pc=None):
    """Per-finger decoded symbol: 0 = rest, else key+1. Mirrors `all_correct_per_tick`.

    `rows` is `[..., io_dim]` of logits (gate thresholded at >= 0, argmax per softmax).
    `drum` picks the flat drum-key axis over pitch class x octave, per the lane's kind.

    On a melodic lane the octave logits MUST be finished with the chain correction
    (`oct_cond` `[..., fingers, pc, octave]`) selected by `sel_pc` `[..., fingers]` — the
    first factor's outcome, which is the target's pitch class here exactly as in training.
    Without it this reads the octave marginal (~53% where the truth is 100%).
    """
    f, w = meta["fingers"], meta["finger_width"]
    pc, oct_ = meta["key_pc_bins"], meta["key_octave_bins"]
    blocks = rows[..., : f * w].reshape(rows.shape[:-1] + (f, w))
    on = blocks[..., 0] >= 0.0
    if drum:
        key = blocks[..., 1 + pc + oct_ :].argmax(-1)
    else:
        oct_logits = blocks[..., 1 + pc : 1 + pc + oct_]
        if oct_cond is not None:
            assert sel_pc is not None, "conditioning the octave needs its selector"
            # each finger's correction row for the selected pitch class
            oct_logits = oct_logits + np.take_along_axis(
                oct_cond, sel_pc[..., None, None], axis=-2
            )[..., 0, :]
        key = oct_logits.argmax(-1) * pc + blocks[..., 1 : 1 + pc].argmax(-1)
    return np.where(on, key + 1, 0)


def target_symbols(rows, meta, drum):
    """The same symbol off a hard 0/1 io row, where column 0 is the REST sentinel."""
    f, w = meta["fingers"], meta["finger_width"]
    pc, oct_ = meta["key_pc_bins"], meta["key_octave_bins"]
    blocks = rows[..., : f * w].reshape(rows.shape[:-1] + (f, w))
    active = blocks[..., 0] < 0.5
    if drum:
        key = blocks[..., 1 + pc + oct_ :].argmax(-1)
    else:
        key = blocks[..., 1 + pc : 1 + pc + oct_].argmax(-1) * pc + blocks[
            ..., 1 : 1 + pc
        ].argmax(-1)
    return np.where(active, key + 1, 0)


def target_pitch_classes(rows, meta):
    """The target row's per-finger pitch class — the octave chain's selector, `[..., fingers]`."""
    f, w = meta["fingers"], meta["finger_width"]
    pc = meta["key_pc_bins"]
    blocks = rows[..., : f * w].reshape(rows.shape[:-1] + (f, w))
    return blocks[..., 1 : 1 + pc].argmax(-1)


def target_groups(rows, meta):
    """The target row's instrument group — the member chain's selector, `[...]`."""
    s = segments(meta)
    return rows[..., s["restrike"] : s["group"]].argmax(-1)


def instrument_ok(pred, tgt, meta, mem_cond=None, sel_group=None):
    """Chained instrument correctness: group right, and member too where one is named.

    As with the octave, the member logits are the chain's unfinished second factor until
    `mem_cond` `[..., groups, members]` is added at the selected group.
    """
    s = segments(meta)
    pg = pred[..., s["restrike"] : s["group"]].argmax(-1)
    tg = tgt[..., s["restrike"] : s["group"]].argmax(-1)
    mem_logits = pred[..., s["group"] : s["member"]]
    if mem_cond is not None:
        assert sel_group is not None, "conditioning the member needs its selector"
        mem_logits = mem_logits + np.take_along_axis(
            mem_cond, sel_group[..., None, None], axis=-2
        )[..., 0, :]
    pm = mem_logits.argmax(-1)
    tm = tgt[..., s["group"] : s["member"]].argmax(-1)
    has_member = tgt[..., s["restrike"]] < 0.5  # group class 0 is no-instrument
    return (pg == tg) & (~has_member | (pm == tm))


def section_identical_pairs(meta, logits, targets):
    print("\n== 1. identical-input lane pairs (the copy cancels; only queries remain)")
    print("   (raw rim output: the gate columns are exact, the octave/member segments are\n    the chain's unfinished first factor)")
    lanes, gates = meta["lanes"], gate_cols(meta)
    n_pairs = 0
    d_gate, d_full, cos_full = [], [], []
    scale_gate, scale_full = [], []
    for t in range(1, logits.shape[0]):
        inp = targets[t - 1]  # what produced logits[t]
        for a in range(lanes):
            for b in range(a + 1, lanes):
                if a == meta["drum_lane"] or b == meta["drum_lane"]:
                    continue
                if not np.array_equal(inp[a], inp[b]):
                    continue
                n_pairs += 1
                ya, yb = logits[t, a], logits[t, b]
                d_gate.append(np.abs(ya[gates] - yb[gates]).mean())
                scale_gate.append(np.abs(np.concatenate([ya[gates], yb[gates]])).mean())
                d_full.append(np.linalg.norm(ya - yb))
                scale_full.append((np.linalg.norm(ya) + np.linalg.norm(yb)) / 2)
                na, nb = np.linalg.norm(ya), np.linalg.norm(yb)
                cos_full.append(float(ya @ yb / (na * nb)) if na and nb else 1.0)
    if not n_pairs:
        print("   no identical-input lane pairs in this span (unexpected — check the dump)")
        return
    print(f"   pairs: {n_pairs} (over {logits.shape[0] - 1} ticks x 15 non-drum lanes)")
    print(f"   mean |delta gate logit|      {np.mean(d_gate):8.4f}")
    print(f"     against mean |gate logit|  {np.mean(scale_gate):8.4f}"
          f"   -> relative {np.mean(d_gate) / max(np.mean(scale_gate), 1e-9):6.3f}")
    print(f"   mean ||delta row||           {np.mean(d_full):8.4f}")
    print(f"     against mean ||row||       {np.mean(scale_full):8.4f}"
          f"   -> relative {np.mean(d_full) / max(np.mean(scale_full), 1e-9):6.3f}")
    print(f"   mean cos(row_a, row_b)       {np.mean(cos_full):8.4f}"
          "   (1.000 = the two lanes are indistinguishable)")


def section_cross_lane(meta, logits, targets, oct_cond, mem_cond):
    print("\n== 2. cross-lane assignment: joint-correct rate of PREDICTED lane p vs TARGET lane t")
    lanes = meta["lanes"]
    melodic = [c for c in range(lanes) if c != meta["drum_lane"]]
    T = logits.shape[0]

    tgt_sym = np.stack([target_symbols(targets[:, c], meta, False) for c in melodic])
    # a target tick "changed" when its io row differs from the same lane's previous row
    changed = np.zeros((len(melodic), T), dtype=bool)
    for i, c in enumerate(melodic):
        changed[i, 0] = True
        changed[i, 1:] = np.any(targets[1:, c] != targets[:-1, c], axis=-1)

    S = np.full((len(melodic), len(melodic)), np.nan)
    for i, p in enumerate(melodic):
        for j, t in enumerate(melodic):
            m = changed[j]
            if not m.any():
                continue
            # The chain's selector is TARGET lane t's outcome — the cell asks "does lane p's
            # prediction reproduce lane t's tick", so lane t supplies both factors' truth.
            pred_sym = decode_symbols(
                logits[:, p][m], meta, False,
                oct_cond[:, p][m], target_pitch_classes(targets[:, t][m], meta),
            )
            fingers_ok = np.all(pred_sym == tgt_sym[j][m], axis=-1)
            instr = instrument_ok(
                logits[:, p][m], targets[:, t][m], meta,
                mem_cond[:, p][m], target_groups(targets[:, t][m], meta),
            )
            S[i, j] = float(np.mean(fingers_ok & instr))

    # A lane that never sounds in the span has a constant all-rest target, so EVERY lane
    # scores ~100% against it and it says nothing about assignment — the same vacuous
    # population the frontier metrics skip. Print the whole matrix, judge on sounding lanes.
    sounds = np.array([bool((tgt_sym[j] != 0).any()) for j in range(len(melodic))])

    print("   rows = predicted lane, cols = target lane (%, over that target's changed ticks)")
    print("   `*` marks a lane that actually sounds in the span; the rest are vacuous")
    print("         " + " ".join(f"{c}{'*' if sounds[j] else ' '}".rjust(5)
                                 for j, c in enumerate(melodic)))
    for i, c in enumerate(melodic):
        cells = " ".join("   --" if np.isnan(v) else f"{100 * v:5.1f}" for v in S[i])
        print(f"   {c:3d}{'*' if sounds[i] else ' '} |{cells}")

    if sounds.sum() < 2:
        print("\n   fewer than 2 sounding lanes in this span — the matrix cannot discriminate")
        return
    idx = np.flatnonzero(sounds)
    Sv = S[np.ix_(idx, idx)]  # sounding lanes only, both axes
    diag = np.diag(Sv).copy()
    off = Sv.copy()
    np.fill_diagonal(off, np.nan)
    with np.errstate(invalid="ignore"):
        best_off = np.nanmax(off, axis=1)
    wins = int(np.nansum(diag >= best_off))
    n = len(idx)
    print(f"\n   over the {n} SOUNDING lanes:")
    print(f"     diagonal mean {100 * np.nanmean(diag):.1f}%   "
          f"best off-diagonal mean {100 * np.nanmean(best_off):.1f}%")
    print(f"     lanes whose own target is their best match: {wins}/{n}"
          f"   ({n}/{n} = roles are committed)")


def section_raw_coherence(meta, logits):
    print("\n== 3. raw cross-lane logit coherence (context: includes the lane-specific copy)")
    print("   (raw rim output, unconditioned — see section 1)")
    melodic = [c for c in range(meta["lanes"]) if c != meta["drum_lane"]]
    Y = logits[:, melodic]  # [T, 15, io]

    def mean_pair_cos(A):
        n = np.linalg.norm(A, axis=-1, keepdims=True)
        U = A / np.maximum(n, 1e-9)
        C = U @ np.swapaxes(U, -1, -2)  # [T, 15, 15]
        m = ~np.eye(len(melodic), dtype=bool)
        return float(C[:, m].mean())

    print(f"   as emitted                       mean pairwise cos {mean_pair_cos(Y):7.4f}")
    print(f"   after removing each tick's mean  mean pairwise cos "
          f"{mean_pair_cos(Y - Y.mean(axis=1, keepdims=True)):7.4f}")


def section_static_maps(model_path):
    print("\n== 4. static read-map coherence (mechanism, from the weights alone)")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import bpk_read

    data, meta, base = bpk_read.load(model_path)
    for name in ("lane_addr_in", "lane_addr_out"):
        if name not in meta:
            print(f"   {name}: absent (dense rim — lane_address_rank is None)")
            continue
        values, shape = bpk_read.get(data, meta, base, name)
        M = np.array(values, dtype=np.float32).reshape(shape)
        idx = [c for c in range(shape[0]) if c != 9]
        F = M[idx].reshape(len(idx), -1)
        mean = F.mean(0)
        shared = ((F @ mean) / (mean @ mean))[:, None] * mean
        energy = (shared**2).sum(1) / (F**2).sum(1)
        U = F / np.linalg.norm(F, axis=1, keepdims=True)
        C = U @ U.T
        off = C[~np.eye(len(idx), dtype=bool)]
        print(f"   {name:15s} shared energy {100 * energy.mean():5.1f}%   "
              f"pairwise |cos| {np.abs(off).mean():.4f}   (chance {1 / np.sqrt(F.shape[1]):.4f})")


def main():
    args = [a for a in sys.argv[1:]]
    model_path = None
    if "--model" in args:
        i = args.index("--model")
        model_path = args[i + 1]
        del args[i : i + 2]
    if not args:
        print(__doc__)
        raise SystemExit(2)
    dump_dir = args[0]

    meta, logits, targets, oct_cond, mem_cond = load(dump_dir)
    print(f"lane-diag: {dump_dir}")
    print(f"   {meta['ticks']} ticks x {meta['lanes']} lanes x {meta['io_dim']} io "
          f"| {meta['fingers']} fingers | lane order {meta['lane_order']} | drum lane "
          f"{meta['drum_lane']}")

    section_identical_pairs(meta, logits, targets)
    section_cross_lane(meta, logits, targets, oct_cond, mem_cond)
    section_raw_coherence(meta, logits)
    if model_path:
        section_static_maps(model_path)


if __name__ == "__main__":
    main()
