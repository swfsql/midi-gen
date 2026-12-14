# Melodic note loudness the parser drops: velocity and channel volume (CC7) x expression (CC11).
# Effective level = vel/127 * cc7/127 * cc11/127. Throwaway.
import os, struct, sys, collections

sys.path.insert(0, "scripts")
from midi_stat import _vlq

root = sys.argv[1]
vel_hist = collections.Counter()
eff_hist = collections.Counter()
silent_songs = collections.Counter()
echo_like = 0
total = 0
for f in sorted(os.listdir(root)):
    if not f.endswith(".mid"):
        continue
    b = open(os.path.join(root, f), "rb").read()
    if b[0:4] != b"MThd":
        continue
    i = 8 + struct.unpack(">I", b[4:8])[0]
    evs = []
    while i < len(b) and b[i:i + 4] == b"MTrk":
        n = struct.unpack(">I", b[i + 4:i + 8])[0]
        t = b[i + 8:i + 8 + n]
        i += 8 + n
        j, now, running, seq = 0, 0, None, 0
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
                # Controllers sort before notes at one tick.
                evs.append((now, 0 if k == 0xB0 else 1, seq, k, ch, a, v))
            elif k in (0xC0, 0xD0):
                j += 1
            elif s == 0xFF:
                j += 1
                m, j = _vlq(t, j)
                j += m
            elif s in (0xF0, 0xF7):
                m, j = _vlq(t, j)
                j += m
            seq += 1
    evs.sort()
    cc7 = [100] * 16  # GM reset default
    cc11 = [127] * 16
    song_silent = 0
    for (now, _, _, k, ch, a, v) in evs:
        if k == 0xB0 and a == 7:
            cc7[ch] = v
        elif k == 0xB0 and a == 11:
            cc11[ch] = v
        elif k == 0x90 and v > 0 and ch != 9:
            total += 1
            vel_hist[min(v // 16, 7)] += 1
            eff = v / 127 * cc7[ch] / 127 * cc11[ch] / 127
            eff_hist["<0.05" if eff < 0.05 else "<0.15" if eff < 0.15 else "<0.30" if eff < 0.30 else ">=0.30"] += 1
            if eff < 0.05:
                song_silent += 1
    if song_silent:
        silent_songs[f] = song_silent
print("melodic notes", total)
print("velocity bins (16 wide):", {"%d-%d" % (k * 16, k * 16 + 15): round(v / total, 3) for k, v in sorted(vel_hist.items())})
print("effective level vel*cc7*cc11:", {k: round(v / total, 3) for k, v in sorted(eff_hist.items())})
print("songs with notes under 0.05 level:", len(silent_songs), "top:", silent_songs.most_common(3))
