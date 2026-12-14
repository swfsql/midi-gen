# Measure what parse_smf drops or distorts in the corpus (PPQ 24). Throwaway.
import os, struct, sys, collections

sys.path.insert(0, "scripts")
from midi_stat import _vlq

root = sys.argv[1]
c = collections.Counter()
songs = collections.defaultdict(set)
for f in sorted(os.listdir(root)):
    if not f.endswith(".mid"):
        continue
    b = open(os.path.join(root, f), "rb").read()
    if b[0:4] != b"MThd":
        continue
    div = struct.unpack(">H", b[12:14])[0]
    i = 8 + struct.unpack(">I", b[4:8])[0]
    evs = []
    while i < len(b) and b[i:i + 4] == b"MTrk":
        n = struct.unpack(">I", b[i + 4:i + 8])[0]
        t = b[i + 8:i + 8 + n]
        i += 8 + n
        j, now, running = 0, 0, None
        while j < len(t):
            d, j = _vlq(t, j)
            now += d
            s = t[j]
            if s < 0x80:
                s = running
            else:
                j += 1
                running = s
            k, ch = s & 0xF0, s & 0x0F
            if k in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
                a, v = t[j], t[j + 1]
                j += 2
                evs.append((now, k, ch, a, v))
            elif k in (0xC0, 0xD0):
                j += 1
            elif s == 0xFF:
                j += 1
                m, j = _vlq(t, j)
                j += m
            elif s in (0xF0, 0xF7):
                m, j = _vlq(t, j)
                j += m
    evs.sort(key=lambda e: e[0])
    open_n = collections.Counter()
    onsets = collections.defaultdict(set)
    for (now, k, ch, a, v) in evs:
        if k == 0x90 and v > 0:
            open_n[(ch, a)] += 1
            if ch != 9:
                c["mel_onsets"] += 1
                err = abs(now * 24 / div - round(now * 24 / div))
                if err > 0.25:
                    c["mel_onset_off_grid_gt_quarter_tick"] += 1
                    songs["off_grid"].add(f)
            onsets[round(now * 24 / div)].add((ch, a))
        elif k == 0x80 or (k == 0x90 and v == 0):
            if open_n[(ch, a)] > 0:
                open_n[(ch, a)] -= 1
        elif k == 0xB0:
            name = {64: "cc64_sustain", 7: "cc7_volume", 11: "cc11_expression", 10: "cc10_pan",
                    0: "cc0_bank", 1: "cc1_mod", 91: "cc91_reverb", 93: "cc93_chorus"}.get(a)
            if name:
                c[name] += 1
                songs[name].add(f)
                if a == 64 and v >= 64:
                    c["cc64_down"] += 1
        elif k == 0xE0:
            val = (v << 7) | a
            if val != 8192:
                c["pitch_bend_nonzero"] += 1
                songs["pitch_bend_nonzero"].add(f)
    unclosed = sum(open_n.values())
    if unclosed:
        c["unclosed_notes"] += unclosed
        songs["unclosed_notes"].add(f)
    ticks = sorted(onsets)
    for p, q in zip(ticks, ticks[1:]):
        c["onset_gaps"] += 1
        if q - p <= 2:
            c["onset_gap_1_2_ticks"] += 1
    for tck, s in onsets.items():
        if len(s) > 12:
            c["ticks_over_12_onsets"] += 1
            songs["ticks_over_12_onsets"].add(f)
for k in sorted(c):
    print("%-38s %9d  songs %d" % (k, c[k], len(songs.get(k, ()))))
