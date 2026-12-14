# Gap (in beats) from a channel-9 hit to the vel-0 NoteOn that follows on the same key. Throwaway.
# Note-offs show a short, fixed gap; real hits would land on the rhythmic grid with varied gaps.
import sys, os, struct, collections

sys.path.insert(0, "scripts")
from midi_stat import _vlq

root = sys.argv[1]
gaps = collections.Counter()
same_song_ratio = []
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
                if ch == 9 and k == 0x90:
                    evs.append((now, 0 if v == 0 else 1, a))
            elif k in (0xC0, 0xD0):
                j += 1
            elif s == 0xFF:
                j += 1
                m, j = _vlq(t, j)
                j += m
            elif s in (0xF0, 0xF7):
                m, j = _vlq(t, j)
                j += m
    evs.sort()
    hits = sum(1 for e in evs if e[1])
    zeros = len(evs) - hits
    if zeros:
        same_song_ratio.append(zeros / hits)
    last_on = {}
    for (now, is_on, key) in evs:
        if is_on:
            last_on[key] = now
        elif key in last_on:
            gaps[round((now - last_on.pop(key)) / div, 3)] += 1
tot = sum(gaps.values())
print("vel-0 count per hit in the 155 songs: median %.3f" % sorted(same_song_ratio)[len(same_song_ratio) // 2])
flat = sorted(g for g, c in gaps.items() for _ in range(c))
for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
    print("gap p%d: %.3f beats" % (int(q * 100), flat[int(q * (len(flat) - 1))]))
print("share under 0.5 beat: %.3f" % (sum(1 for g in flat if g < 0.5) / len(flat)))
for g, c in gaps.most_common(8):
    print("gap %.3f beats: %.1f%%" % (g, 100 * c / tot))
