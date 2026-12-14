# For channel-9 vel-0 NoteOns: how many close an open note on the same key (note-off role)? Throwaway.
import sys, os, struct, collections

sys.path.insert(0, "scripts")
from midi_stat import _vlq

root = sys.argv[1]
c = collections.Counter()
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
                if ch == 9 and k == 0x90:
                    evs.append((now, 0 if v == 0 else 1, seq, a, v))
                elif ch == 9 and k == 0x80:
                    evs.append((now, 0, seq, a, -1))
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
    open_keys = collections.Counter()
    for (now, is_on, _, key, v) in evs:
        if is_on:
            open_keys[key] += 1
        elif v == 0:
            if open_keys[key] > 0:
                open_keys[key] -= 1
                c["vel0_closes_open_note"] += 1
            else:
                c["vel0_with_no_open_note"] += 1
        elif open_keys[key] > 0:
            open_keys[key] -= 1
print(dict(c))
