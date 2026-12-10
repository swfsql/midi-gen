#!/usr/bin/env python3
"""Inspect lane identity from `--lane-diag` dumps (`BACKLOG.md` open item 1).

Requires **numpy** to reduce full logit tensors rather than a few scalars.

Reads the dump written by `midi-gen --lane-diag` (see
`auto_regressive::generation::lane_diag`): `logits.npy`, `targets.npy`, `octave_cond.npy`,
`member_cond.npy`, `named_cond.npy`, and `meta.json` for one teacher-forced span of the
sample song.

Applying the chain correction is required. The rim emits unconditioned base logits for
octave and member. Adding the correction selected by the first factor's outcome (pitch
class or instrument group, here from the target as in training) finishes the second factor.
That correction decides the register, so reading an octave argmax off the raw segment
scores only the marginal (~53% vs 100% conditioned). Every decode below applies it, matching
`regression_loss` and the sampler.

`named_cond.npy` holds the third chain: the correction added to the change slot named by the
scheduler (`IoArConfig::named_cond`). The analysis below omits it because it compares lanes
whose input io is identical (resting, no instrument). Such a lane is not the actor, so its
mask and correction are zero. Any new analysis that reads an acting lane's logits must add
`named_cond.npy` to avoid reading a marginal for that change slot.

    scripts/lane_diag.py <artifacts>/<name>--NNN/lane-diag
    scripts/lane_diag.py <artifacts>/<name>--NNN/lane-diag --model <artifacts>/<name>--NNN/ar-model.bpk

The span is teacher-forced, so every lane receives its correct input each tick and cannot
drift into another lane's part. What appears instead is a single-tick leak (measured in
section 2), which is the per-tick propensity before feedback compounds it in a free run.

Five measurements on a teacher-forced dump:

1. IDENTICAL-INPUT PAIRS.
   Output tick `t` is predicted from input tick `t-1`. Memoryless parts of the model
   (the rim copy `beta * logit_view(io)`, the rectified veto) depend only on that lane's
   own input io. Two lanes with byte-identical input io share those terms, so any
   difference in their output logits comes from their queries. Resting lanes with no
   instrument are common (~26% of channels never sound).
   A `mean |delta gate|` near 0 means the model cannot tell those lanes apart.

2. CROSS-LANE ONSET BLEED.
   Measures whether a holding lane fires when another lane has an onset on that tick.
   This catches cross-contamination, which complements the assignment matrix below.
   Reports the bleed rate against ticks where no other lane has an onset, and whether the
   leaked note carries the other lane's pitch class.

3. CROSS-LANE ASSIGNMENT.
   `S[p, t]` is the joint-correct rate of predicted lane `p` scored against target lane `t`
   on ticks where target lane `t` changes. If the model commits to per-lane roles, the
   diagonal dominates each row and column. The drum lane is excluded because its io uses
   flat `DRUM_KEYS` instead of pitch class x octave.

4. RAW CROSS-LANE LOGIT COHERENCE.
   Includes the lane-specific rim copy, which understates collapse.
   Reported before and after subtracting each tick's cross-lane mean.

5. STATIC READ-MAP COHERENCE (with `--model`).
   Measures the shared-energy fraction of `lane_addr_out` across the 15 non-drum lanes.

On a FREE-RUN dump (`lane-diag-free/`), sections 1-4 do not apply because there is no aligned
ground truth past the teacher-forced prefix. Three free-run sections run instead:

F1. WHO PLAYS. Onsets per lane over the free run, split into busy and sparse lanes.
F2. ONSETS PER LANE OVER TIME. Tracks whether one lane drops to zero while another grows.
F3. SPARSE-LANE COINCIDENCE. Counts sparse-lane onsets that land on a tick where a busy
    lane also has an onset. Reports how often they share a pitch class against random chance.
"""

import json
import sys
import os

import numpy as np


def load(dump_dir):
    """Load a teacher-forced or free-run dump (`meta['mode']`).

    In a free run, `targets` holds the model's own legality-projected ticks instead of the
    real song. The correction tables are absent because the sampler finished the chain
    host-side, and `predicted` marks the boundary after the teacher-forced prefix.
    """
    with open(os.path.join(dump_dir, "meta.json")) as f:
        meta = json.load(f)
    logits = np.load(os.path.join(dump_dir, "logits.npy"))
    targets = np.load(os.path.join(dump_dir, "targets.npy"))
    t, lanes, io_dim = logits.shape
    assert targets.shape == logits.shape, (logits.shape, targets.shape)
    assert (t, lanes, io_dim) == (meta["ticks"], meta["lanes"], meta["io_dim"])

    def opt(name, shape):
        path = os.path.join(dump_dir, name)
        if not os.path.exists(path):
            return None
        a = np.load(path)
        assert a.shape == shape, (name, a.shape, shape)
        return a

    oct_cond = opt("octave_cond.npy", (t, lanes, meta["fingers"], meta["key_pc_bins"],
                                       meta["key_octave_bins"]))
    mem_cond = opt("member_cond.npy", (t, lanes, meta["instrument_group_bins"],
                                       meta["instrument_member_bins"]))
    predicted = opt("predicted.npy", (t,))
    return meta, logits, targets, oct_cond, mem_cond, predicted


def segments(meta):
    """End offsets of the io segments, per `IoConfig::split`.

    The tail after `member` holds the scheduler: the global stack bit, the `acting` one-hot
    across 16 lanes, and the `change` one-hot naming the change slot. Missing fields default to 0.
    """
    f, w = meta["fingers"], meta["finger_width"]
    note_on = f * w
    restrike = note_on + f
    group = restrike + meta["instrument_group_bins"]
    member = group + meta["instrument_member_bins"]
    stack = member + meta.get("stack_width", 1)
    acting = stack + meta.get("acting_width", 0)
    change = acting + meta.get("change_bins", 0)
    return dict(note_on=note_on, restrike=restrike, group=group, member=member,
                stack=stack, acting=acting, change=change)


def note_gate_cols(meta):
    """Column index of each finger's note-gate logit (column 0 of its block)."""
    f, w = meta["fingers"], meta["finger_width"]
    return np.arange(f) * w


def decode_symbols(lane_ticks, meta, drum, oct_cond=None, sel_pc=None):
    """Per-finger decoded symbol: 0 = rest, else key + 1. Mirrors `all_correct_per_tick`.

    `lane_ticks` is `[..., io_dim]` of logits (note gate thresholded at >= 0, argmax per softmax).
    `drum` selects the flat drum-key axis over pitch class x octave.

    On a melodic lane, finish the octave logits with `oct_cond` `[..., fingers, pc, octave]`
    indexed by `sel_pc` `[..., fingers]` (the target pitch class, matching training). Without
    this correction, decoding reads only the octave marginal (~53% vs 100% conditioned).
    """
    f, w = meta["fingers"], meta["finger_width"]
    pc, oct_ = meta["key_pc_bins"], meta["key_octave_bins"]
    blocks = lane_ticks[..., : f * w].reshape(lane_ticks.shape[:-1] + (f, w))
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


def target_symbols(lane_ticks, meta, drum):
    """Decode per-finger symbols from a hard 0/1 io where column 0 is the rest sentinel."""
    f, w = meta["fingers"], meta["finger_width"]
    pc, oct_ = meta["key_pc_bins"], meta["key_octave_bins"]
    blocks = lane_ticks[..., : f * w].reshape(lane_ticks.shape[:-1] + (f, w))
    active = blocks[..., 0] < 0.5
    if drum:
        key = blocks[..., 1 + pc + oct_ :].argmax(-1)
    else:
        key = blocks[..., 1 + pc : 1 + pc + oct_].argmax(-1) * pc + blocks[
            ..., 1 : 1 + pc
        ].argmax(-1)
    return np.where(active, key + 1, 0)


def target_pitch_classes(lane_ticks, meta):
    """Return the target's per-finger pitch class (`[..., fingers]`), the octave chain selector."""
    f, w = meta["fingers"], meta["finger_width"]
    pc = meta["key_pc_bins"]
    blocks = lane_ticks[..., : f * w].reshape(lane_ticks.shape[:-1] + (f, w))
    return blocks[..., 1 : 1 + pc].argmax(-1)


def target_groups(lane_ticks, meta):
    """Return the target's instrument group (`[...]`), the member chain selector."""
    s = segments(meta)
    return lane_ticks[..., s["restrike"] : s["group"]].argmax(-1)


def instrument_ok(pred, tgt, meta, mem_cond=None, sel_group=None):
    """Chained instrument correctness: group matches, and member matches when named.

    Finish the member logits by adding `mem_cond` `[..., groups, members]` at `sel_group`.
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
    print("\n== 1. identical-input lane pairs (the rim copy cancels, so only queries remain)")
    print("   (raw rim output: the note-gate columns are exact, the octave/member segments are\n    the chain's unfinished first factor)")
    lanes, note_gates = meta["lanes"], note_gate_cols(meta)
    n_pairs = 0
    d_note_gate, d_full, cos_full = [], [], []
    scale_note_gate, scale_full = [], []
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
                d_note_gate.append(np.abs(ya[note_gates] - yb[note_gates]).mean())
                scale_note_gate.append(
                    np.abs(np.concatenate([ya[note_gates], yb[note_gates]])).mean())
                d_full.append(np.linalg.norm(ya - yb))
                scale_full.append((np.linalg.norm(ya) + np.linalg.norm(yb)) / 2)
                na, nb = np.linalg.norm(ya), np.linalg.norm(yb)
                cos_full.append(float(ya @ yb / (na * nb)) if na and nb else 1.0)
    if not n_pairs:
        print("   no identical-input lane pairs in this span (unexpected — check the dump)")
        return
    print(f"   pairs: {n_pairs} (over {logits.shape[0] - 1} ticks x 15 non-drum lanes)")
    print(f"   mean |delta note-gate logit|      {np.mean(d_note_gate):8.4f}")
    print(f"     against mean |note-gate logit|  {np.mean(scale_note_gate):8.4f}"
          f"   -> relative {np.mean(d_note_gate) / max(np.mean(scale_note_gate), 1e-9):6.3f}")
    print(f"   mean ||delta logits||             {np.mean(d_full):8.4f}")
    print(f"     against mean ||logits||         {np.mean(scale_full):8.4f}"
          f"   -> relative {np.mean(d_full) / max(np.mean(scale_full), 1e-9):6.3f}")
    print(f"   mean cos(lane_a, lane_b)          {np.mean(cos_full):8.4f}"
          "   (1.000 = the two lanes are indistinguishable)")


def section_onset_bleed(meta, logits, targets):
    """Measure false note-on bleed onto holding lanes when another lane has an onset.

    Complements the assignment matrix: checks whether a lane fires while holding instead of
    checking whether one lane impersonates another on changed ticks.
    """
    print("\n== 2. cross-lane ONSET BLEED (a holding lane firing when another lane onsets)")
    nT, nL = logits.shape[0], logits.shape[1]
    f, w = meta["fingers"], meta["finger_width"]
    pc = meta["key_pc_bins"]
    melodic = [c for c in range(nL) if c != meta["drum_lane"]]

    tb = targets[:, :, : f * w].reshape(nT, nL, f, w)
    lb = logits[:, :, : f * w].reshape(nT, nL, f, w)
    active = tb[..., 0] < 0.5
    onset = active & ~np.concatenate([np.zeros((1, nL, f), bool), active[:-1]], 0)
    holding = np.all(targets == np.concatenate([targets[:1], targets[:-1]], 0), axis=-1)
    fires = (lb[..., 0] >= 0.0) & ~active  # argmax note gate on where the target rests
    prob = 1.0 / (1.0 + np.exp(-lb[..., 0]))  # what generation actually draws
    pc_pred = lb[..., 1 : 1 + pc].argmax(-1)
    pc_tgt = tb[..., 1 : 1 + pc].argmax(-1)

    other = np.array(
        [[any(onset[t, a].any() for a in melodic if a != b) for b in melodic]
         for t in range(nT)]
    )
    hold = holding[:, melodic]
    rest = ~active[:, melodic]
    for label, m in (("another lane onsets", hold & other), ("no other onset", hold & ~other)):
        if not m.any():
            continue
        print(f"   {label:22s} argmax {100 * fires[:, melodic][m].mean():.3f}%   "
              f"sampled {100 * prob[:, melodic][m][rest[m]].mean():.3f}%   "
              f"({m.sum()} lane-ticks)")

    # Check whether the leaked note matches another lane's onset pitch class vs random chance.
    hits, matches, base = 0, 0, []
    per_lane = {}
    for t in range(nT):
        pcs = {int(pc_tgt[t, a, i]) for a in melodic for i in range(f) if onset[t, a, i]}
        if not pcs:
            continue
        base.append(len(pcs) / pc)
        for b in melodic:
            if not holding[t, b]:
                continue
            for i in range(f):
                if fires[t, b, i]:
                    hits += 1
                    per_lane[b] = per_lane.get(b, 0) + 1
                    matches += int(pc_tgt[t, b, i] * 0 + pc_pred[t, b, i]) in pcs
    if hits:
        print(f"   leaked notes: {hits}; pitch class equals one just onset elsewhere "
              f"{matches}/{hits} = {100 * matches / hits:.0f}%  "
              f"(chance {100 * np.mean(base):.0f}%)")
        print("   by lane: " + ", ".join(f"{k}:{v}" for k, v in sorted(per_lane.items())))
    else:
        print("   no leaked notes in this span")


def section_cross_lane(meta, logits, targets, oct_cond, mem_cond):
    print("\n== 3. cross-lane assignment: joint-correct rate of PREDICTED lane p vs TARGET lane t")
    lanes = meta["lanes"]
    melodic = [c for c in range(lanes) if c != meta["drum_lane"]]
    T = logits.shape[0]

    tgt_sym = np.stack([target_symbols(targets[:, c], meta, False) for c in melodic])
    # a target tick "changed" when its io differs from the same lane's previous io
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
            # Condition with target lane t's outcome to test if lane p reproduces lane t's tick.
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

    # A lane that never sounds has an all-rest target, so every lane scores ~100% on it.
    # Print the full matrix, but score only sounding lanes.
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
    print("\n== 4. raw cross-lane logit coherence (context: includes the lane-specific rim copy)")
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


def free_run_sections(meta, targets, predicted):
    """Run the free-run analyses on the model's committed stream (`targets`, see `load`).

    Past the teacher-forced prefix, there is no aligned ground truth. These sections measure
    who plays, when each lane plays, and whether sparse lanes copy busy lanes.
    """
    nT, nL = targets.shape[0], targets.shape[1]
    f, w = meta["fingers"], meta["finger_width"]
    pc = meta["key_pc_bins"]
    melodic = [c for c in range(nL) if c != meta["drum_lane"]]
    seed = int((predicted < 0.5).sum()) if predicted is not None else 0

    tb = targets[:, :, : f * w].reshape(nT, nL, f, w)
    active = tb[..., 0] < 0.5
    onset = active & ~np.concatenate([np.zeros((1, nL, f), bool), active[:-1]], 0)
    pc_of = tb[..., 1 : 1 + pc].argmax(-1)

    free = np.zeros(nT, bool)
    free[seed:] = True
    counts = {c: int(onset[free, c].sum()) for c in melodic}
    busy = [c for c in melodic if counts[c] >= max(1, max(counts.values()) / 4)]
    sparse = [c for c in melodic if c not in busy and counts[c] > 0]

    print(f"\n== F1. who plays (free run, {nT - seed} ticks past a {seed}-tick seed)")
    print("   onsets per lane: " + ", ".join(f"{c}:{counts[c]}" for c in melodic if counts[c]))
    print(f"   busy {busy}   sparse {sparse}")

    print("\n== F2. onsets per lane over time (the drain / hand-off metric)")
    nwin = 8
    edges = np.linspace(seed, nT, nwin + 1).astype(int)
    print("   lane |" + "".join(f"{edges[i]:>6}" for i in range(nwin)))
    for c in melodic + [meta["drum_lane"]]:
        row = [int(onset[edges[i]:edges[i + 1], c].sum()) for i in range(nwin)]
        if sum(row):
            print(f"   {c:4d} |" + "".join(f"{v:6d}" for v in row))
    # Count sounding lanes per window; rising counts show accumulating cross-lane bleed.
    live = [
        int(sum(onset[edges[i]:edges[i + 1], c].any() for c in range(nL)))
        for i in range(nwin)
    ]
    print("   ---- |" + "-" * (6 * nwin))
    print("  lanes |" + "".join(f"{v:6d}" for v in live))
    print("   (a lane whose column goes to zero while another's grows is the hand-off;")
    print("    a rising `lanes` row is contamination accumulating over the run)")

    if not sparse or not busy:
        print("\n== F3. skipped: need both a busy and a sparse lane in the free run")
        return
    print("\n== F3. do the sparse lanes' notes come from the busy lanes?")
    coincident = matched = total_on = 0
    base = []
    for t in range(seed, nT):
        busy_pcs = {int(pc_of[t, a, i]) for a in busy for i in range(f) if onset[t, a, i]}
        for b in sparse:
            for i in range(f):
                if not onset[t, b, i]:
                    continue
                total_on += 1
                if busy_pcs:
                    coincident += 1
                    matched += int(pc_of[t, b, i]) in busy_pcs
                    base.append(len(busy_pcs) / pc)
    # Compare against the fraction of free-run ticks that carry any busy-lane onset.
    busy_tick = np.array([bool(onset[t, busy].any()) for t in range(nT)])
    base_coin = busy_tick[seed:].mean()
    print(f"   sparse-lane onsets: {total_on}")
    if total_on:
        print(f"     coincident with a busy lane's onset: {coincident} "
              f"({100 * coincident / total_on:.0f}%, baseline {100 * base_coin:.0f}% of ticks "
              f"carry one)")
        if coincident == total_on and total_on >= 4:
            print(f"       ...all of them, p ~ {base_coin ** total_on:.1e} if independent")
    if coincident:
        print(f"     ...and sharing its pitch class:      {matched} "
              f"({100 * matched / coincident:.0f}%, chance {100 * np.mean(base):.0f}%)")
        print("   a high share here is one lane's material surfacing on another")


def section_static_maps(model_path):
    print("\n== 5. static read-map coherence (mechanism, from the weights alone)")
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

    meta, logits, targets, oct_cond, mem_cond, predicted = load(dump_dir)
    mode = meta.get("mode", "teacher-forced")
    print(f"lane-diag: {dump_dir}   [{mode}]")
    print(f"   {meta['ticks']} ticks x {meta['lanes']} lanes x {meta['io_dim']} io "
          f"| {meta['fingers']} fingers | lane order {meta['lane_order']} | drum lane "
          f"{meta['drum_lane']}")

    if mode == "free-run":
        # `targets` holds the model's own stream, so there is no aligned ground truth or
        # correction table for teacher-forced sections.
        free_run_sections(meta, targets, predicted)
    else:
        section_identical_pairs(meta, logits, targets)
        section_onset_bleed(meta, logits, targets)
        section_cross_lane(meta, logits, targets, oct_cond, mem_cond)
        section_raw_coherence(meta, logits)
    if model_path:
        section_static_maps(model_path)


if __name__ == "__main__":
    main()
