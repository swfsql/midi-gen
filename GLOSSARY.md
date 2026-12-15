# midi-gen

A beat-relative Mamba-3 slice autoregressor (`SliceAr`) that generates
polyphonic multi-instrument MIDI songs of arbitrary duration.

This glossary defines only the terms of this project. Other terms come from two
glossaries that this project uses with the same meaning:

- Block terms (plant, head, gate, transition, readout, …) live in the
  [burn-mamba glossary](../burn-mamba/GLOSSARY.md).
- Container terms (sequence, token, network, layer stack, cache, window, step,
  prime, decode, class latent, row, padding, slot, …) live in the
  [burn-stack glossary](../burn-stack/GLOSSARY.md).

## Language

### Songs, time, and slices

**Channel**:
One of the 16 MIDI channels of a song. Channel 9 holds the drums.
_Avoid_: track (for a MIDI channel)

**MIDI tick**:
The raw time unit of a MIDI file. The TPQN header of the file sets its length.
_Avoid_: tick (alone, for this unit)

**Beat tick**:
One quantized beat-relative time unit at `PPQ = 24` ticks per quarter note.
Every MIDI file normalizes onto this grid from its own TPQN.
_Avoid_: frame, wall-clock step

**Slice**:
One beat-relative simultaneity step of a song. A slice holds a `delta` in
`0..=48` beat ticks and a canonically sorted list of events starting at that
beat tick.
_Avoid_: frame, grid tick

**Wait slice**:
An empty slice with `delta = 48` inserted when a rest exceeds 48 beat ticks.

**Overflow slice**:
A continuation slice with `delta = 0` created when one beat tick has more than
`max_events_per_slice` events.

**Event**:
One discrete musical action inside a slice: `Tempo`, `DrumKit`, `Drum`, or
`Melodic`. A melodic note names its voice and carries a quantized duration bin.
A drum hit has no duration.

**Voice**:
One melodic `(channel, instrument)` pair of a song. Voices are numbered in
first-onset order, up to 16 for each song. Two channels that play one
instrument are two voices.
_Avoid_: slot, lane, track (for a voice)

**Roster**:
The instrument of each voice of a song: the melodic ensemble that the song
declares before its first slice. A slice can only play a voice of the roster.
_Avoid_: ensemble (as a data term), instrument set

**Roster step**:
The step before slice 0 that declares the roster. It is not a slice and holds
no event.

**Instrument group**:
One of the 16 General MIDI melodic families (`0..16`).

**Active harmony**:
The deterministic 128-pitch binary vector of melodic pitches sounding right
before a slice, computed from earlier emitted notes.

**Causal slice context**:
The deterministic feature vector computed at `t_m` from slices `< m`. It holds
active harmony (`128`), active voices (`16`, the voices that sound right before
the slice), and sinusoidal beat phase (`16`). It feeds both the slice encoder
and the slice decoder.

### The model

**Event embedding**:
The shared `EventEmbed` sum of discrete factor embeddings that maps one event
to `d_inner`.

**Slice encoder**:
The bidirectional intra-slice Transformer that encodes the events of one slice,
its delta time, and optional active harmony into one temporal input vector.

**Temporal stack**:
The `burn-mamba` `Layers<Mamba3>` stack that maps the slice sequence to one
temporal context vector per slice with `O(1)` recurrent state.

**Slice decoder**:
The causal intra-slice Transformer and factored conditional heads that predict
the delta time and canonical event sequence of the next slice.

**Start latent**:
A class latent of the `Start` level. Start latents open each song, and the
output at the last one predicts slice 0.
_Avoid_: seed, start token

**Output head**:
One categorical factor of the next slice distribution, with its exact NLL loss.
Examples: `delta`, `kind`, `voice`, `pitch`, `dur`, `drum`, `tempo`, `kit`,
`roster`.
_Avoid_: head (alone)

### Training and generation

**Epoch**:
One full shuffled pass over every playable song in the corpus, grouped into
length-bucketed mini-batches.

**Decode mode**:
The rule that picks discrete classes from categorical logits during generation:
`Greedy` (argmax) or `Sampled` (temperature plus nucleus top-p).

**Free run**:
A decode that feeds each predicted slice back as the next input.
_Avoid_: generation (alone)

**Render**:
A `.mid` file written by a decode or reference export.

**Teacher-forced render**:
A render whose temporal inputs are the real slices of a song and whose outputs
are the decoded predictions of the model.

**Ground-truth render**:
A render of the parsed real slices of a song, with no model prediction.
_Avoid_: quantized song
