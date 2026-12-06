# Mid-song instrument changes in the corpus, in the *representation's* terms.
#
# `note_sequence::parse` does not store a program change as an event. It keeps a running
# `active_instruments[16]`, stamps it onto each note-on, and then builds a per-tick
# sustained attribute out of the note stamps: the first note's instrument is back-filled to
# tick 0 and every later note forward-fills to the end of the song. Consequences this script
# reproduces exactly:
#
#   * a program change with no note after it is invisible;
#   * a channel with no notes at all is "no-instrument" (group 0) for the whole song, and a
#     channel with notes carries an instrument from tick 0 — so the io can never show a
#     none -> instrument or instrument -> none transition;
#   * a channel *can* change from one instrument to another mid-song, and that is what this
#     script counts.
#
# Program -> class mapping mirrors `song/instruments`: NON_DRUM_PROGRAMS (114 classes) for
# channels != 9, DRUM_PROGRAMS (7 classes, unknown -> kit 0) for channel 9, and the
# group x member axes the io actually carries.
#
# Timing is the default `NoteSequenceConfig`: quantization 192 @ TPQN 960 @ 120 bpm =
# 100 ms per quantized tick. mido resolves the tempo map for us, so a song with tempo
# changes lands on the same grid the Rust parse builds.
#
# Usage:
#   python3 scripts/instrument_changes.py --dir <corpus> [--verbose]

import argparse
import glob
import io
import os
from collections import Counter

import mido

MS_PER_QUANTIZED_TICK = 0.100  # seconds

# --- song/instruments tables -------------------------------------------------------------

NON_DRUM_PROGRAMS = [
    0, 1, 2, 4, 5, 6, 7,
    8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 30,
    32, 33, 35, 36, 37, 38, 39,
    40, 41, 42, 43, 44, 45, 46, 47,
    48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63,
    65, 66, 67, 68, 69, 70, 71,
    72, 73, 74, 75, 76, 77, 78, 79,
    81, 82, 83, 86, 87,
    88, 89, 90, 91, 92, 93, 94, 95,
    96, 97, 98, 99, 100, 101, 102, 103,
    104, 106, 107, 108, 110, 111,
    112, 113, 114, 115, 116, 117, 118, 119,
    121, 122, 123, 127,
]
DRUM_PROGRAMS = [0, 8, 24, 25, 32, 40, 48]
NON_DRUM_TO_INDEX = {p: i for i, p in enumerate(NON_DRUM_PROGRAMS)}
DRUM_TO_INDEX = {p: i + len(NON_DRUM_PROGRAMS) for i, p in enumerate(DRUM_PROGRAMS)}
GROUP_DRUMS = 17

FAMILY_SIZES = [0] * 16
for _p in NON_DRUM_PROGRAMS:
    FAMILY_SIZES[_p // 8] += 1
FAMILY_OFFSETS = [0] * 17
for _f in range(16):
    FAMILY_OFFSETS[_f + 1] = FAMILY_OFFSETS[_f] + FAMILY_SIZES[_f]


def instrument_index(program, is_drum):
    """`InstrumentIndex::from_{drum,non_drum}_program`. Rust panics on an unmapped melodic
    program; we return None so a corpus outlier is reported instead of crashing."""
    if is_drum:
        return DRUM_TO_INDEX.get(program, len(NON_DRUM_PROGRAMS))
    return NON_DRUM_TO_INDEX.get(program)


def group_member(index):
    """`InstrumentIndex::group` / `::member` — the two axes the io row carries."""
    if index >= len(NON_DRUM_PROGRAMS):
        return GROUP_DRUMS, index - len(NON_DRUM_PROGRAMS)
    group = 1 + NON_DRUM_PROGRAMS[index] // 8
    return group, index - FAMILY_OFFSETS[group - 1]


# --- per-song analysis -------------------------------------------------------------------


def open_midi(path):
    """mido rejects the corpus's one RIFF-wrapped file (`.mid` holding RMID); midly reads it,
    so strip the wrapper and keep the song in the population."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] == b"RIFF":
        data = data[data.index(b"MThd"):]
        return mido.MidiFile(file=io.BytesIO(data))
    return mido.MidiFile(path)


def analyse(path):
    mid = open_midi(path)
    active = [None] * 16          # running program class, as the parse keeps it
    ticks = [dict() for _ in range(16)]  # quantized tick -> instrument class (last write wins)
    pc_events = [0] * 16          # program changes seen
    unmapped = Counter()          # melodic programs outside NON_DRUM_PROGRAMS

    t = 0.0
    for msg in mid:               # mido iteration yields tempo-resolved delta seconds
        t += msg.time
        if msg.type == "program_change":
            ch = msg.channel
            pc_events[ch] += 1
            idx = instrument_index(msg.program, ch == 9)
            if idx is None:
                unmapped[msg.program] += 1
            else:
                active[ch] = idx
        elif msg.type == "note_on":
            ch = msg.channel
            # non-drum vel==0 is a note-off; on ch9 it is a hit (parse rule)
            if ch != 9 and msg.velocity == 0:
                continue
            if active[ch] is None:
                # note on an unset instrument defaults to program 0 for that channel
                active[ch] = DRUM_TO_INDEX[0] if ch == 9 else NON_DRUM_TO_INDEX[0]
            ticks[ch][round(t / MS_PER_QUANTIZED_TICK)] = active[ch]

    out = []
    for ch in range(16):
        stamps = sorted(ticks[ch].items())
        changes = []
        for (prev_tick, prev_i), (tick, i) in zip(stamps, stamps[1:]):
            if i != prev_i:
                changes.append((prev_tick, tick, prev_i, i))
        out.append(
            {
                "channel": ch,
                "sounds": len(stamps) > 0,
                "n_note_ticks": len(stamps),
                "span": (stamps[0][0], stamps[-1][0]) if stamps else None,
                "pc_events": pc_events[ch],
                "classes": len({i for _, i in stamps}),
                "changes": changes,
            }
        )
    return out, unmapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="the directory of the .mid files to read")
    ap.add_argument("--verbose", action="store_true", help="list every changing lane")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "*.mid")))
    songs_with_changes = 0
    lanes_total = lanes_sounding = lanes_changing = 0
    changes_total = group_changes = member_only = drum_lane_changes = 0
    per_lane_counts = Counter()
    dead_pcs = 0
    unmapped_all = Counter()
    gap_ticks = []
    change_pos = []   # (musical step of the change, song length in steps)

    for path in files:
        try:
            lanes, unmapped = analyse(path)
        except Exception as exc:  # a malformed file should not abort the sweep
            print(f"!! {os.path.basename(path)}: {exc}")
            continue
        unmapped_all.update(unmapped)
        song_changes = 0
        song_len = max((l["span"][1] for l in lanes if l["span"]), default=0)
        for lane in lanes:
            lanes_total += 1
            if not lane["sounds"]:
                dead_pcs += lane["pc_events"]
                continue
            lanes_sounding += 1
            n = len(lane["changes"])
            per_lane_counts[n] += 1
            if n:
                lanes_changing += 1
                song_changes += n
                changes_total += n
                if lane["channel"] == 9:
                    drum_lane_changes += n
                for prev_tick, tick, a, b in lane["changes"]:
                    gap_ticks.append(tick - prev_tick)
                    change_pos.append((tick, song_len))
                    if group_member(a)[0] == group_member(b)[0]:
                        member_only += 1
                    else:
                        group_changes += 1
        if song_changes:
            songs_with_changes += 1
            if args.verbose:
                changed = [
                    f"ch{l['channel']}x{len(l['changes'])}" for l in lanes if l["changes"]
                ]
                print(f"{os.path.basename(path):55s} {song_changes:3d}  {' '.join(changed)}")

    print()
    print(f"songs                              {len(files)}")
    print(f"songs with >=1 mid-song change     {songs_with_changes}"
          f"  ({100 * songs_with_changes / max(1, len(files)):.1f}%)")
    print(f"lane slots (16 per song)           {lanes_total}")
    print(f"  sounding                         {lanes_sounding}")
    print(f"  sounding and changing            {lanes_changing}"
          f"  ({100 * lanes_changing / max(1, lanes_sounding):.1f}% of sounding)")
    print(f"mid-song change events             {changes_total}")
    print(f"  crossing a group boundary        {group_changes}")
    print(f"  same group, different member     {member_only}")
    print(f"  on the drum lane (ch9 kit swap)  {drum_lane_changes}")
    print(f"program changes on silent lanes    {dead_pcs}  (invisible to the representation)")
    if unmapped_all:
        print(f"unmapped melodic programs          {dict(unmapped_all)}")
    if gap_ticks:
        gap_ticks.sort()
        n = len(gap_ticks)
        print(f"gap to the change, quantized ticks "
              f"min {gap_ticks[0]}  p50 {gap_ticks[n // 2]}  "
              f"p90 {gap_ticks[min(n - 1, int(0.9 * n))]}  max {gap_ticks[-1]}")
    if change_pos:
        # The window curriculum has never got past ~2.6 windows of 192 aligned grid ticks
        # (~500 grid ticks). One musical step spans >= 1 grid tick, so counting changes
        # inside the first 500 *steps* is an upper bound on how many are ever trained.
        reach = 500
        seen = sum(1 for tick, _ in change_pos if tick < reach)
        frac = sorted(t / L for t, L in change_pos if L)
        n = len(frac)
        print()
        print(f"change position, fraction of song  min {frac[0]:.2f}  p50 {frac[n // 2]:.2f}"
              f"  max {frac[-1]:.2f}")
        print(f"changes within the first {reach} steps   {seen} / {len(change_pos)}"
              f"  (upper bound on what the curriculum has ever reached)")
    print()
    print("changes per sounding lane:")
    for k in sorted(per_lane_counts):
        print(f"  {k:3d}  {per_lane_counts[k]}")


if __name__ == "__main__":
    main()
