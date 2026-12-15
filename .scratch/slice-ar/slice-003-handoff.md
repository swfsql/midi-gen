# SLICE-003: the rebuilt `SliceAr` trains stably and memorizes window-0 down to 0.41 nats per slot

The overhaul works end to end. `loss/total` fell from `12.5` to `0.41` on a smooth log-linear line, and every head except `tempo` passed 90% accuracy. Teacher-forced recall on the sample song climbs over the whole run.

**Status:** `SLICE-004` ran on `d9aeb4d` without Direction A. It is the post-fix baseline (the three commits below). `SLICE-005` is the first Direction A run (roster step and voice pointer head, v0.10.0).

This handoff is for the next design session. The session builds Direction A (see [Status](#status-after-slice-003)). Appendix A labels where every number comes from. Re-measure any number before you build on it.

## Status after SLICE-003

Three commits on `neon` landed after the run. `SLICE-003` weights do not load on this code.

| Commit | Change | Effect on data or output |
| --- | --- | --- |
| `fb1ef38` | `parse_smf` reads a channel-9 `NoteOn` with velocity `0` as a note-off. | Removes `292,483` phantom drum hits in `155` songs. About `217k` of the old `733,049` slices existed only because of them. |
| `328c53b` (v0.9.0) | `Event::Drum` holds only `key`. The `drum_dur` head is gone (eight heads). `to_smf` ends each drum hit after `DRUM_EXPORT_TICKS = 48` or at the next hit on the same key. | Drum duration is not audible (Appendix C). The user decided to drop it. |
| `d4d1cf3` | `decode_one_slice` masks every head with `canonical_after`. `parse_smf` keeps the longest copy of a melodic `(instrument, pitch)` at one tick. The teacher-forced render uses the real delta. | Generated slices hold no duplicates and no out-of-order events. The data loses `7,769` copies (`0.55%` of melodic notes). Teacher-forced renders stay on the real grid. |

Each checkpoint also writes `teacher-forced-greedy.mid` next to `teacher-forced-sampled.mid`, so the user hears model choices without `T = 1.0` sampling noise.

**No training run uses these three commits alone.** The user decided to build Direction A on top of them and train it as `SLICE-004`. Keep the `SLICE-003` scope: `max_windows_per_song = 1`, window `512`, `batch_size = 2`, the same LR schedule, `runescape-harmony.mid` as the sample song, about `9.6k` steps, and VRAM at or below `4.6 GB`.

`SLICE-003` is the baseline for `SLICE-004`. A difference between the two includes the three commits as well as Direction A. The `loss/total` of `SLICE-004` does not compare with `SLICE-003`, because the easy phantom targets are gone. Compare on `harmony` renders. The log line "Loaded 415 songs" of `SLICE-004` must show about `513k` slices, minus the dedup.

## The model limit is voice binding, and the representation causes it

`runescape-harmony.mid` has no phantom drum hits, so this evidence holds after the fixes. The numbers come from earlier sessions (Appendix A).

- **Teacher-forced renders, `e40–e47` pooled (`2,689` notes):** `61.7%` correct `(program, pitch)`. `13.6%` right pitch on a wrong program that is in the song ensemble. `4.0%` right pitch on a program outside the ensemble. `20.7%` wrong pitch.
- **`seeded-greedy` leaves `harmony` within 2–6 slices after the 32-slice seed.** At `e47`, `257` of `441` notes (`58%`) form an in-order subsequence of `runescape-baroque.mid`, against `32%` for `harmony` and `15%` for an unrelated control. Both songs use Harpsichord (`program 6`).

The code confirms the mechanism:

- `SliceContextTracker` (`src/song/slice/mod.rs`) keeps sounding pitches (`128`) and sounding or seen instruments (`228`). It never keeps which instrument plays which pitch.
- `instr_seen` latches. In free-run, one stray instrument draw stays in the context for the rest of the song. This is still open.
- One `CLS` vector per slice carries up to 12 events across many instruments through one Mamba-3 stream.

A corpus fact raises the stakes. `21.7%` of melodic notes are in unison with another program at the same tick, and `17.2%` more are octave-doubled with another program. To get these right, the model must know which voices double each other in this song. The context removes exactly that information.

## Directions

Costs list the user's time and GPU time. The agent's implementation time is minutes to an hour, and it is not the constraint.

### Direction A (earlier recommendation): voice slots, roster header and per-voice context

1. **Voice = `(channel, program)`.** Measured max is `16` per song, and no song is above `16`. `137` songs play one program on 2+ channels, and the current form merges them. Number the slots in first-onset order in each song.
2. **Roster header.** A dedicated header step before musical slice 0 declares slot to program for every voice, including voices that enter late (about 7 programs per song first play after onset group 32). Do not put the roster into slice 0. Voices per song reach p90 `14` and max `16`, above `max_events_per_slice = 12`, so slice 0 would overflow before its first note.

   Seedless generation picks the ensemble first. Seeded generation can pin it. This replaces the `instr_seen` latch.
3. **Voice pointer.** The 114-way instrument head becomes a 16-way slot head, masked to the declared roster. Canonical order inside a slice becomes `(slot, pitch)`, and `canonical_after` follows.
4. **Per-voice context tokens** replace `active_harmony`, `active_instruments` and `instr_seen`. One token per voice holds the program embedding, the projection of that voice's held pitches, and ticks since its last onset. The slice encoder and decoder attend over these tokens.
5. **A kept measurement script in `scripts/`** for the wrong-voice rate and the time to leave the seed song. Run it on the `SLICE-003` renders first. The kill criterion needs this baseline. Those renders come from the old decoder (no mask, and the teacher-forced render used the predicted delta), so align notes by onset order, not by exact tick.

- **Kill criterion:** at about `e47` on `harmony`, the in-ensemble wrong-voice rate under teacher forcing stays at or above `10%`, or `seeded-greedy` still leaves the song within about 10 slices.
- **Cost:** about 1 h of user review and launch, then about 7 h of unattended GPU.

### Direction B: melodic transposition augmentation

Shift melodic pitches by `±5` semitones per epoch. Drums stay. The tracker recomputes context from the shifted events. This attacks the attractor rails of 415 memorized prefixes. Ship it as a flag and disable it in the run that tests A, so the kill criterion of A stays clean.

- **Kill criterion:** by about `e40`, free-run still has an in-order overlap of `50%` or more with one training song.
- **Cost:** one run.

### Direction C (full break): axial per-voice Mamba-3

Use the voice slots of A. Fold up to 16 voices into the batch dimension, with a narrow Mamba-3 stream per voice (`d_voice = 64–96`) and cross-voice attention every 2–3 layers. Voice identity becomes structural.

- **Kill criterion:** it does not fit `4.6 GB` at a window of 384 slices or more, or `acc/head/delta` falls below the A run. The VRAM fit is an unchecked guess.
- **Cost:** about 2–3 h of user review and several runs.

### Cheap probes

- **`instr_seen` pinning:** pin `instr_seen` to the true roster of `harmony` during `seeded-greedy`. If the jump to `baroque` stops, the latch drives the jump.
This probe does not gate A. Run it next to A if it helps.

## Decisions by the user

- Drum duration is dropped (`328c53b`). The SGM data and a listening test agree (Appendix C).
- `runescape-harmony.mid` stays the sample song, so renders compare across runs.
- `BACKLOG.md` holds evidence from before the overhaul. The user plans to remove it. Do not read its evidence as current.

## Appendix A: provenance of numbers

| Source | Numbers | Status |
| --- | --- | --- |
| `SLICE-003` TensorBoard and `train.log` | loss curve, head accuracies, `733,049` slices | Exact. The slice count predates `fb1ef38`. |
| Earlier sessions (scripts discarded, three metrics: aligned onset groups, in-order LCS, exact tick) | `61.7 / 13.6 / 4.0 / 20.7%`, the jump to `baroque`, 2–6 slices | Not re-measured. Re-measure on the `SLICE-003` renders with the kept script of Direction A. |
| Earlier sessions, never confirmed | seedless delta collapse (median `3` ticks, `99.9 → 112` BPM), a duplicate at slice 43 | Unverified. The duplicate class is now impossible (`d4d1cf3`). |
| This session (`tools/`, Appendix D) | Appendices B and C | Measured. Approximate, because the Python parse is not the Rust parse. |

The census in `notes.md` (`733,049` slices, `2,154,148` notes) predates `fb1ef38`. An earlier claim that window 0 covers `41.5%` of the corpus is wrong. With the old parser it is `28.6%`.

## Appendix B: corpus facts

The Python census skips `runescape-attack 1.mid` (RIFF-wrapped). It matches the Rust slice count of `harmony` (`768`) exactly.

- **Slices:** `730,454` with the old drum bug (Rust: `733,049`), `513,057` without it. `387` of `414` songs have more than 512 slices.
- **Window 0 with the old parser:** `16.9%` of its slices were phantom drum slices. In the `155` affected songs, the median was `48%` and the max `65%`.
- **Ensemble:** melodic programs per song p50 `11`, p90 `14`, max `15`. `(channel, program)` voices max `16`. `44` songs change the program on a channel. `harmony` has `12` programs and no phantom drum hits.
- **Doubling:** `21.7%` of melodic notes are in unison with another program, and `17.2%` are octave-doubled with another program.
- **Duplicates:** `7,769` extra melodic `(program, pitch)` copies at one tick (`0.55%`). `d4d1cf3` removes them.
- **Timing:** `3.5%` of melodic onsets sit more than a quarter tick off the 24-PPQ grid. `8.4%` of gaps between onset ticks are 1–2 ticks (strums or jitter, unchecked). `8,250` ticks in `247` songs hold more than 12 onsets and split into overflow slices with delta `0`.
- **Dropped controls:** velocity and volume (`CC7 × CC11`): `0.7%` of melodic notes are under `0.05` of full level, and `90.6%` are at `0.30` or more. Pitch bend: `25,069` events in `104` songs. Modulation (`CC1`): `266,271` events in `295` songs. Pan: all songs. Sustain pedal and bank select: one song each.
- **Drum note-offs:** channel 9 holds `449,823` hits, `292,483` velocity-0 `NoteOn` events and `157,340` `NoteOff` events. `99.99%` of the velocity-0 events close an open note on the same key. `97.6%` come less than half a beat after their hit (median `0.198` beats). They are sequencer note-offs, not hits.

## Appendix C: drum duration is not audible

The SGM-V2.01 soundfont ("STANDARD 1" kit) gives every drum key in the corpus a one-shot sample. Each release is 8–28 times longer than its sample, so a note-off does not change the sound. For example, crash 1 has a `2.97 s` sample and a `50 s` release. Keys `89, 90, 91, 96` have no sample in this kit, and the corpus uses them `23` times in total. A listening A/B test over all 65 corpus drum keys (16th note against 3 beats) gave no audible difference.

## Appendix D: tools

The scripts are in `.scratch/slice-ar/tools/`. Run them from the repo root, because they import `scripts/midi_stat.py`. Each takes `<corpus-dir>` or a file path as its argument.

| Script | Output |
| --- | --- |
| `census.py` | Slices, window-0 coverage, doubling, duplicates, rosters and voices per song. It mirrors the fixed drum parse, without the dedup of `d4d1cf3`. |
| `drum_vel0.py`, `drum_vel0_pairing.py`, `drum_vel0_gap.py` | Channel-9 event counts, note-off pairing and gap distribution. |
| `data_breakage.py`, `loudness.py` | Dropped controls, unclosed notes, grid error, overflow ticks and effective note level. |
| `sf2_drums.py <file.sf2>` | Sample length, loop mode and release of each corpus drum key. |
| `drum_duration_ab.py <out.mid>` | The A/B listening file for all 65 drum keys. `drum_names.py` holds the key list. |
