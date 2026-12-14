# Write an A/B MIDI file for every drum key in the corpus (DRUM_KEYS in src/song/instruments).
# Each key plays once short (1/16 note), then once long (3 beats), on the default kit (program 0).
# If the synth honors drum note-offs, the short hit is cut and the long hit rings. Throwaway.
import os, struct, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drum_names import DRUM_KEYS, GM_NAMES

TPQ = 480
SHORT, LONG, SLOT = TPQ // 4, TPQ * 3, TPQ * 4


def vlq(n):
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))


def meta_text(kind, text):
    data = text.encode()
    return bytes([0xFF, kind]) + vlq(len(data)) + data


events = [  # (abs_tick, order, bytes): order puts note-offs before note-ons at one tick.
    (0, 0, b"\xff\x51\x03" + (600000).to_bytes(3, "big")),  # 100 BPM
    (0, 0, bytes([0xC9, 0])),  # default drum kit
]
t = TPQ
for key in DRUM_KEYS:
    name = "%d %s" % (key, GM_NAMES.get(key, "(no GM name)"))
    events.append((t, 0, meta_text(0x06, name + " short")))
    events.append((t + SLOT, 0, meta_text(0x06, name + " long")))
    for dur in (SHORT, LONG):
        events.append((t, 2, bytes([0x99, key, 100])))
        events.append((t + dur, 1, bytes([0x89, key, 0])))
        t += SLOT
events.sort()
track = b""
now = 0
for (tick, _, data) in events:
    track += vlq(tick - now) + data
    now = tick
track += vlq(TPQ) + b"\xff\x2f\x00"
smf = b"MThd" + struct.pack(">IHHH", 6, 0, 1, TPQ) + b"MTrk" + struct.pack(">I", len(track)) + track
open(sys.argv[1], "wb").write(smf)
print("wrote %s: %d keys, %.1f min at 100 BPM" % (sys.argv[1], len(DRUM_KEYS), t / TPQ * 0.6 / 60))
