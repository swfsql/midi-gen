#!/usr/bin/env python3
"""Per-channel statistics for the renders in an artifacts dir — the *audible* readout.

Why this exists: the TensorBoard frontier metrics all decode through an **argmax** at
`note gate >= 0`, while generation **samples** `rng.random_bool(sigmoid(note gate))`. A note
gate sitting at
sigmoid = 0.4 is "correct" to every metric and fires 40% of the time when rendered, so the
charts can look healthy while the `.mid` is a wall of noise. This script reads the `.mid`
files directly and reports what you would hear.

The headline mode is `--against`, which scores a render against the ground-truth
`quantized-song-*.mid` and splits its onsets into two populations:

  * **spurious** — onsets on channels that are SILENT in the reference span. Under the
    `teacher-forced` render (real io in, the model's own answer out) these cannot be drift;
    they are the per-tick distribution's false positives, one number for "how much does
    silence leak".
  * **voiced** — onsets on the channels that genuinely sound. Read together they separate a
    threshold problem (spurious falls, voiced holds) from a knowledge problem (both fall).

Only `teacher-forced` is directly comparable channel by channel. A **free-run** render invents
its own arrangement, so which channels it plays on is not required to match the reference —
for those, read `total` and its ratio to the reference instead.

**Phase markers are stripped.** `SmfState::emit_marker_note` writes a diagnostic note on ALL
16 channels at once — C3 at the song start, C5 at the teacher->free-run switch, C4 at the end
(`generation::MARKER_KEY_*`) — so a teacher-forced render carries 2 per channel and a free-run
3. They are detected structurally (a marker key struck by every channel on the same MIDI
tick), not by subtracting a hardcoded count, since which markers appear depends on the render
mode.

No third-party dependencies: the SMF parser below is ~60 lines and `mido` is not installed on
the training host.

Usage
-----
    scripts/midi_stat.py FILE.mid...                    # per-channel table per file
    scripts/midi_stat.py --against REF.mid FILE.mid...  # score renders against the truth
    scripts/midi_stat.py --against ART/quantized-song-0-0.mid ART/ar-sample-*/*.mid

    # `quantization` (one musical step, in MIDI ticks) sets the "1-musical-step note"
    # threshold. It is read from a run's config when you point at one, else it defaults to 192.
    scripts/midi_stat.py --config ART/ar-training_config.json --against ... ...
"""

import glob
import json
import os
import struct
import sys
from collections import defaultdict

# `generation::MARKER_KEY_{START,SWITCH,END}` — distinct octaves of C, written to every
# channel at once, so they stay identifiable even if they blend.
MARKER_KEYS = (48, 72, 60)  # C3 song start, C5 teacher->free-run switch, C4 end
MARKER_CHANNELS = 16  # a marker is struck on ALL of them; a real unison never is

# `NoteSequenceConfig::quantization`: one musical step in MIDI ticks. A note this short lasted
# a single musical step — the shape a sampled false positive takes, since the next musical step
# un-strikes it.
DEFAULT_QUANTIZATION = 192


# ---------------------------------------------------------------- SMF parsing


def _vlq(b, i):
    v = 0
    while True:
        c = b[i]
        i += 1
        v = (v << 7) | (c & 0x7F)
        if not c & 0x80:
            return v, i


def parse(path):
    """Read a Standard MIDI File into `(division, [(abs_midi_tick, channel, kind, key, value)])`.

    `kind` is `"on"` / `"off"` / `"prog"`. Note-on with velocity 0 is folded into `"off"`
    (the running-status idiom). Tracks are merged and the result is sorted by absolute MIDI
    tick.
    Meta and sysex events are skipped; controllers and pitch bend are parsed only far enough
    to advance past them.
    """
    b = open(path, "rb").read()
    if b[0:4] != b"MThd":
        raise ValueError(f"{path}: not a MIDI file")
    header_len = struct.unpack(">I", b[4:8])[0]
    _fmt, _ntrk, division = struct.unpack(">HHH", b[8:14])

    tracks = []
    i = 8 + header_len
    while i < len(b):
        if b[i : i + 4] != b"MTrk":
            raise ValueError(f"{path}: expected MTrk at {i}, got {b[i:i + 4]!r}")
        n = struct.unpack(">I", b[i + 4 : i + 8])[0]
        tracks.append(b[i + 8 : i + 8 + n])
        i += 8 + n

    events = []
    for t in tracks:
        i, now, running = 0, 0, None
        while i < len(t):
            d, i = _vlq(t, i)
            now += d
            status = t[i]
            if status < 0x80:  # running status: the byte is data, reuse the last status
                status = running
            else:
                i += 1
                running = status
            kind, channel = status & 0xF0, status & 0x0F
            if kind in (0x80, 0x90, 0xA0, 0xB0, 0xE0):  # two data bytes
                a, v = t[i], t[i + 1]
                i += 2
                if kind == 0x90:
                    events.append((now, channel, "on" if v else "off", a, v))
                elif kind == 0x80:
                    events.append((now, channel, "off", a, v))
            elif kind in (0xC0, 0xD0):  # one data byte
                a = t[i]
                i += 1
                if kind == 0xC0:
                    events.append((now, channel, "prog", a, 0))
            elif status == 0xFF:  # meta
                i += 1
                n, i = _vlq(t, i)
                i += n
            elif status in (0xF0, 0xF7):  # sysex
                n, i = _vlq(t, i)
                i += n
            else:
                raise ValueError(f"{path}: unknown status 0x{status:02X} at {i}")
    events.sort(key=lambda e: e[0])
    return division, events


def marker_midi_ticks(events):
    """The `(midi_tick, key)` pairs that are diagnostic phase markers, not music.

    Structural, not a count: a marker is a marker key struck by every channel on the same
    MIDI tick. Which markers a file carries depends on the render mode (a free-run has the
    extra teacher->free-run C5), so subtracting a fixed number per channel silently miscounts.
    """
    hits = defaultdict(set)
    for midi_tick, channel, kind, key, _v in events:
        if kind == "on" and key in MARKER_KEYS:
            hits[(midi_tick, key)].add(channel)
    return {tk for tk, chans in hits.items() if len(chans) >= MARKER_CHANNELS}


class SongStats:
    """One `.mid` reduced to what the renders are judged on."""

    def __init__(self, path, quantization=DEFAULT_QUANTIZATION):
        self.path = path
        self.quantization = quantization
        self.division, events = parse(path)
        markers = marker_midi_ticks(events)

        self.onsets = defaultdict(int)  # channel -> real (non-marker) note-ons
        self.programs = defaultdict(set)  # channel -> program numbers selected
        self.durations = defaultdict(list)  # channel -> note lengths in MIDI ticks
        self.last_midi_tick = 0
        pending = defaultdict(list)  # (channel, key) -> onset MIDI ticks awaiting a note-off

        for midi_tick, channel, kind, key, _v in events:
            self.last_midi_tick = max(self.last_midi_tick, midi_tick)
            if kind == "prog":
                self.programs[channel].add(key)
            elif kind == "on":
                if (midi_tick, key) in markers:
                    continue
                self.onsets[channel] += 1
                pending[(channel, key)].append(midi_tick)
            elif kind == "off" and pending[(channel, key)]:
                self.durations[channel].append(midi_tick - pending[(channel, key)].pop(0))

    def total(self):
        return sum(self.onsets.values())

    def voiced_channels(self):
        """Channels bearing at least one real onset — 'this channel sounds in this span'."""
        return [c for c in range(16) if self.onsets[c] > 0]

    def all_durations(self):
        return [d for c in range(16) for d in self.durations[c]]

    def one_musical_step_fraction(self):
        """Share of notes lasting a single musical step — the shape of a sampled false positive.

        Returns `None` when nothing sounded (no notes to take a share of).
        """
        d = self.all_durations()
        if not d:
            return None
        return sum(1 for x in d if x <= self.quantization) / len(d)


# ---------------------------------------------------------------- reporting


def _pct(x):
    return "  --" if x is None else f"{100 * x:3.0f}%"


def print_table(stats):
    """Per-channel dump of one file."""
    print(f"== {stats.path}  division={stats.division} last_midi_tick={stats.last_midi_tick}")
    print(f"   {'chan':>4} {'onsets':>7} {'median dur':>11} {'1-musical-step':>14}  programs")
    for c in range(16):
        if not stats.onsets[c] and not stats.programs[c]:
            continue
        d = sorted(stats.durations[c])
        median = d[len(d) // 2] if d else 0
        short = sum(1 for x in d if x <= stats.quantization) / len(d) if d else None
        drum = " (drums)" if c == 9 else ""
        print(
            f"   {c:>4} {stats.onsets[c]:>7} {median:>11} {_pct(short):>14}  "
            f"{sorted(stats.programs[c])}{drum}"
        )
    print(
        f"   TOTAL {stats.total()} onsets on {len(stats.voiced_channels())} channels; "
        f"1-musical-step {_pct(stats.one_musical_step_fraction())}"
    )


def print_comparison(reference, renders):
    """Score each render against the ground truth. See the module docstring."""
    voiced = reference.voiced_channels()
    quiet = [c for c in range(16) if c not in voiced]
    never = [c for c in range(16) if not reference.programs[c]]
    print(f"reference: {reference.path}")
    print(f"   {reference.total()} onsets on channels {voiced}")
    print(f"   quiet in this span: {quiet}")
    print(f"   never instrumented: {never}")
    print()
    print(
        f"   {'render':<44} {'spurious':>9} {'voiced':>8} {'total':>7} "
        f"{'vs ref':>8} {'1-musical-step':>14} {'channels':>8}"
    )
    for r in renders:
        spurious = sum(r.onsets[c] for c in quiet)
        v = sum(r.onsets[c] for c in voiced)
        ratio = r.total() / reference.total() if reference.total() else float("nan")
        name = r.path
        if len(name) > 44:
            name = "..." + name[-41:]
        print(
            f"   {name:<44} {spurious:>9} {v:>8} {r.total():>7} {ratio:>7.2f}x "
            f"{_pct(r.one_musical_step_fraction()):>14} {len(r.voiced_channels()):>8}"
        )
    print(
        f"   {'(reference)':<44} {0:>9} {reference.total():>8} {reference.total():>7} "
        f"{1.0:>7.2f}x {_pct(reference.one_musical_step_fraction()):>14} {len(voiced):>8}"
    )


# ---------------------------------------------------------------- cli


def quantization_from_config(path):
    """Read `note_sequence_config.quantization` out of an `ar-training_config.json`."""
    with open(path) as f:
        return json.load(f)["note_sequence_config"]["quantization"]


def main(argv):
    reference_path, config_path, files = None, None, []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--against":
            i += 1
            reference_path = argv[i]
        elif a == "--config":
            i += 1
            config_path = argv[i]
        elif a in ("-h", "--help"):
            print(__doc__)
            return 0
        else:
            files.extend(sorted(glob.glob(a)) if any(ch in a for ch in "*?[") else [a])
        i += 1

    quantization = DEFAULT_QUANTIZATION
    if config_path:
        quantization = quantization_from_config(config_path)
    elif reference_path:
        # convenience: a render dir usually sits next to the run's config
        guess = os.path.join(os.path.dirname(reference_path), "ar-training_config.json")
        if os.path.exists(guess):
            quantization = quantization_from_config(guess)

    if not files:
        print(__doc__)
        return 2

    if reference_path:
        reference = SongStats(reference_path, quantization)
        print_comparison(reference, [SongStats(f, quantization) for f in files])
    else:
        for f in files:
            print_table(SongStats(f, quantization))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
