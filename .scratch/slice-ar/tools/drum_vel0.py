# Count channel-9 NoteOn vel>0 vs vel==0 (which parse_smf treats as new drum hits). Throwaway.
import sys, os, struct, collections

sys.path.insert(0, "scripts")
from midi_stat import _vlq

root = sys.argv[1]
c = collections.Counter()
songs_hit = 0
for f in sorted(os.listdir(root)):
    if not f.endswith(".mid"):
        continue
    b = open(os.path.join(root, f), "rb").read()
    if b[0:4] != b"MThd":
        continue
    hl = struct.unpack(">I", b[4:8])[0]
    i = 8 + hl
    local = collections.Counter()
    while i < len(b) and b[i:i + 4] == b"MTrk":
        n = struct.unpack(">I", b[i + 4:i + 8])[0]
        t = b[i + 8:i + 8 + n]
        i += 8 + n
        j, running = 0, None
        while j < len(t):
            _, j = _vlq(t, j)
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
                if k == 0x90:
                    local[("drum" if ch == 9 else "mel", "on" if v else "on_v0")] += 1
                elif k == 0x80:
                    local[("drum" if ch == 9 else "mel", "off80")] += 1
            elif k in (0xC0, 0xD0):
                j += 1
            elif s == 0xFF:
                j += 1
                m, j = _vlq(t, j)
                j += m
            elif s in (0xF0, 0xF7):
                m, j = _vlq(t, j)
                j += m
    if local[("drum", "on_v0")]:
        songs_hit += 1
    c.update(local)
print(dict(c))
print("songs with drum vel-0 NoteOn:", songs_hit)
