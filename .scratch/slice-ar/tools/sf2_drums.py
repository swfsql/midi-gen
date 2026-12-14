# Read the GM drum kit (bank 128, preset 0) of an SF2 file. For each drum key, print the sample
# length, loop mode and volume-envelope release. A one-shot sample that is longer than the note
# gets cut at note-off after `release` seconds, so note duration is audible for it. Throwaway.
import struct, sys

GEN_KEYRANGE, GEN_INSTRUMENT, GEN_SAMPLEID, GEN_SAMPLEMODES = 43, 41, 53, 54
GEN_RELEASEVOL, GEN_DECAYVOL, GEN_SUSTAINVOL = 38, 36, 37


def chunks(f, end):
    while f.tell() < end:
        cid, size = struct.unpack("<4sI", f.read(8))
        start = f.tell()
        yield cid, size, start
        f.seek(start + size + (size & 1))


def read_pdta(path):
    pdta = {}
    with open(path, "rb") as f:
        riff, size, form = struct.unpack("<4sI4s", f.read(12))
        assert riff == b"RIFF" and form == b"sfbk"
        for cid, sz, start in chunks(f, 8 + size):
            if cid == b"LIST":
                kind = f.read(4)
                if kind == b"pdta":
                    for sub, ssz, sstart in chunks(f, start + sz):
                        pdta[sub.decode()] = f.read(ssz)
    return pdta


def recs(data, fmt):
    n = struct.calcsize(fmt)
    return [struct.unpack(fmt, data[i:i + n]) for i in range(0, len(data), n)]


p = read_pdta(sys.argv[1])
phdr = recs(p["phdr"], "<20sHHHIII")
pbag = recs(p["pbag"], "<HH")
pgen = recs(p["pgen"], "<HH")
inst = recs(p["inst"], "<20sH")
ibag = recs(p["ibag"], "<HH")
igen = recs(p["igen"], "<HH")
shdr = recs(p["shdr"], "<20sIIIIIBbHH")


def gens(gen_table, bag_table, bag_idx):
    g0, g1 = bag_table[bag_idx][0], bag_table[bag_idx + 1][0]
    out = {}
    for oper, amount in gen_table[g0:g1]:
        out[oper] = amount
    return out


def signed(v):
    return v - 65536 if v >= 32768 else v


def tc_to_s(tc):
    return 2 ** (signed(tc) / 1200)


def in_range(g, key):
    if GEN_KEYRANGE not in g:
        return True
    lo, hi = g[GEN_KEYRANGE] & 0xFF, g[GEN_KEYRANGE] >> 8
    return lo <= key <= hi


pi = next(i for i, h in enumerate(phdr[:-1]) if h[2] == 128 and h[1] == 0)
print("drum preset:", phdr[pi][0].split(b"\0")[0].decode())
pzones = [gens(pgen, pbag, b) for b in range(phdr[pi][3], phdr[pi + 1][3])]
pglobal = pzones[0] if pzones and GEN_INSTRUMENT not in pzones[0] else {}

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drum_names import DRUM_KEYS, GM_NAMES

KEYS = [(k, GM_NAMES.get(k, "-")[:14]) for k in DRUM_KEYS]
print("%-14s %4s %9s %7s %10s" % ("key", "#", "sample_s", "looped", "release_s"))
for key, name in KEYS:
    found = False
    for pz in pzones:
        if GEN_INSTRUMENT not in pz or not in_range(pz, key):
            continue
        ii = pz[GEN_INSTRUMENT]
        izones = [gens(igen, ibag, b) for b in range(inst[ii][1], inst[ii + 1][1])]
        iglobal = izones[0] if izones and GEN_SAMPLEID not in izones[0] else {}
        for iz in izones:
            if GEN_SAMPLEID not in iz or not in_range(iz, key):
                continue
            s = shdr[iz[GEN_SAMPLEID]]
            secs = (s[2] - s[1]) / s[5]
            mode = iz.get(GEN_SAMPLEMODES, iglobal.get(GEN_SAMPLEMODES, 0)) & 3
            rel_tc = signed(iz.get(GEN_RELEASEVOL, iglobal.get(GEN_RELEASEVOL, 65536 - 12000)))
            rel_tc += signed(pz.get(GEN_RELEASEVOL, pglobal.get(GEN_RELEASEVOL, 0)))
            print("%-14s %4d %9.2f %7s %10.3f" % (name, key, secs, "yes" if mode in (1, 3) else "no",
                                                  2 ** (rel_tc / 1200)))
            found = True
            break
        if found:
            break
    if not found:
        print("%-14s %4d   (no zone)" % (name, key))
