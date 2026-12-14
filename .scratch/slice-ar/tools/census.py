# Approximate parse_smf census (PPQ 24, k=12) for canonicalization questions. Throwaway.
import sys, os, math, collections
sys.path.insert(0, "scripts")
from midi_stat import parse

DUR = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 21, 24, 27, 30, 32, 36, 40, 42, 48,
       54, 60, 64, 72, 84, 96, 108, 120, 144, 168, 192, 240, 288, 384, 576]


def dbin(t):
    t = math.log(max(t, 1))
    return min(range(len(DUR)), key=lambda i: abs(math.log(DUR[i]) - t))


root = sys.argv[1]
tot = collections.Counter()
per_song = []
for f in sorted(os.listdir(root)):
    if not f.endswith(".mid"):
        continue
    try:
        div, evs = parse(os.path.join(root, f))
    except Exception as e:
        print("skip", f, e)
        continue
    if div & 0x8000:
        print("smpte", f)
        continue
    prog = [0] * 16
    active = {}
    notes = []
    for (a, ch, kind, key, v) in evs:
        b = round(a * 24 / div)
        if kind == "prog":
            prog[ch] = key
            continue
        if (ch, key) in active and (kind == "off" or kind == "on"):
            i = active.pop((ch, key))
            notes[i][4] = max(1, b - notes[i][0])
        if kind == "off":
            continue
        notes.append([b, ch, prog[ch] if ch != 9 else -1, key, 1])
        active[(ch, key)] = len(notes) - 1
    by = collections.defaultdict(set)
    for (b, ch, p, k, d) in notes:
        by[b].add((p, k, dbin(d)))
    nsl = prev = dupe_slices = dupe_ev = unison = mel = octdbl = 0
    for b in sorted(by):
        gap = b - prev
        nsl += max(0, (gap - 1) // 48)
        prev = b
        evs_t = by[b]
        nsl += max(1, math.ceil(len(evs_t) / 12))
        m = [(p, k) for (p, k, d) in evs_t if p >= 0]
        mel += len(m)
        c = collections.Counter(m)
        d = sum(v - 1 for v in c.values() if v > 1)
        if d:
            dupe_slices += 1
            dupe_ev += d
        pitch_progs = collections.defaultdict(set)
        for (p, k) in set(m):
            pitch_progs[k].add(p)
        for (p, k) in set(m):
            if len(pitch_progs[k]) > 1:
                unison += 1
            elif any(q != p for kk in (k - 12, k + 12) for q in pitch_progs.get(kk, ())):
                octdbl += 1
    progs_ch = collections.defaultdict(set)
    ch_prog = collections.defaultdict(set)
    for (b, ch, p, k, d) in notes:
        if p >= 0:
            progs_ch[p].add(ch)
            ch_prog[ch].add(p)
    ticks = sorted(by)
    idx = {t: i for i, t in enumerate(ticks)}
    first = {}
    for (b, ch, p, k, d) in notes:
        if p >= 0:
            first[p] = min(first.get(p, 1 << 30), idx[b])
    per_song.append(dict(
        f=f, nsl=nsl, roster=len(progs_ch),
        shared=sum(1 for chs in progs_ch.values() if len(chs) > 1),
        chprogchg=sum(1 for s in ch_prog.values() if len(s) > 1),
        late=sum(1 for v in first.values() if v >= 32),
        voices=len({(ch, p) for (b, ch, p, k, d) in notes if p >= 0})))
    tot.update(dict(slices=nsl, w0=min(nsl, 512), mel=mel, dupe_slices=dupe_slices, dupe_ev=dupe_ev,
                    unison=unison, octdbl=octdbl, songs=1, over512=int(nsl > 512)))

print(dict(tot))
print("w0 coverage %.3f" % (tot["w0"] / tot["slices"]))
print("dupe (instr,pitch) extra events per melodic note %.4f, slices with a dupe %d" % (tot["dupe_ev"] / tot["mel"], tot["dupe_slices"]))
print("unison-with-other-instr share %.3f, octave-doubled share %.3f" % (tot["unison"] / tot["mel"], tot["octdbl"] / tot["mel"]))
r = sorted(s["roster"] for s in per_song)
print("roster p50", r[len(r) // 2], "p90", r[int(len(r) * 0.9)], "max", r[-1])
print("songs with a program on 2+ channels", sum(1 for s in per_song if s["shared"]),
      "| songs with a channel changing program", sum(1 for s in per_song if s["chprogchg"]))
print("mean programs first entering at onset-group >= 32: %.2f" % (sum(s["late"] for s in per_song) / len(per_song)))
print([s for s in per_song if "harmony" in s["f"]])
v = sorted(s["voices"] for s in per_song)
print("(channel, program) voices p50", v[len(v) // 2], "p90", v[int(len(v) * 0.9)], "max", v[-1], "songs > 16", sum(1 for x in v if x > 16))
