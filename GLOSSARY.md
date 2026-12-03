# midi-gen

A Mamba-3 autoregressor that generates MIDI songs, one tick at a time, for all
16 MIDI channels at once.

This glossary defines only the terms of this project. The other terms come from
two glossaries, and this project uses them with the same meaning:

- The terms of the blocks (plant, head, gate, transition, readout, …) are in
  the [burn-mamba glossary](../burn-mamba/GLOSSARY.md).
- The terms of the containers (sequence, token, network, layer stack, cache,
  window, step, prime, decode, class latent, row, padding, slot, …) are in the
  [burn-stack glossary](../burn-stack/GLOSSARY.md).

## Language

### Songs and time

**Channel**:
One of the 16 MIDI channels of a song. Channel 9 holds the drums.
_Avoid_: lane (for a channel of the song), track

**MIDI tick**:
The time unit of a MIDI file. The TPQN of the file sets its length.
_Avoid_: tick (alone, for this unit)

**Musical step**:
One quantized slice of the musical time of a song. A musical step spans one or
more ticks.
_Avoid_: step (alone), frame, beat

**Finger**:
One of the places of a lane that hold a sounding key. A resting finger keeps
its last key.
_Avoid_: voice, polyphony slot, note slot

**Restrike**:
A new attack of a key that a finger already holds, with no rest between the
two attacks. A restrike is a pulse: it belongs to the musical step that names
it.
_Avoid_: retrigger

**Instrument group**:
A family of MIDI programs. Group 0 is "no instrument".

**Instrument member**:
One program inside an instrument group.

### Ticks and lanes

**Tick**:
One token of the sequence of a song: one position that the network takes. A
tick holds one lane tick for each of the 16 lanes.
_Avoid_: frame, time step

**Lane**:
One of the 16 io positions of a tick. Lane 9 is the drum lane.
_Avoid_: lane slot, channel (for an io position)

**Lane order**:
The rule that puts each channel of a song in one lane. Channel 9 always goes to
lane 9.
_Avoid_: channel shuffle

**Lane tick**:
One lane at one tick.
_Avoid_: row, cell, channel-tick

**Io**:
The hard 0/1 vector of one lane tick. The network takes the io of a tick and
predicts the io of the next tick, in the same layout.
_Avoid_: row, latent, frame

**Content**:
The io columns that carry music: the fingers, the restrikes and the instrument.
The other columns are the scheduler columns: the stack bit, the acting column
and the change slot.

**Hold**:
A lane tick whose content is equal to the content of the previous tick of its
lane.
_Avoid_: sustain (for a lane tick), repeat

**Changed tick**:
A lane tick whose content is not equal to the content of the previous tick of
its lane.
_Avoid_: transition

**Pre-song io**:
The constant io that the network reads before the first tick. All its fingers
rest, it has no instrument, and its stack bit is 1.
_Avoid_: null tick, pre-song row

### The stacked grammar

**Change slot**:
The part of a lane that one change moves: the instrument, or one finger.
_Avoid_: slot (alone), target

**Stack**:
The ticks of one musical step that has more than one change. Each tick of a
stack applies one change.
_Avoid_: stack (alone, for the layer stack), burst, chord

**Stack bit**:
The io column that tells whether more ticks of the same musical step follow.
On the grid, all 16 lanes of a tick have the same stack bit.
_Avoid_: continuation flag

**Settled tick**:
The last tick of a musical step. It holds the full musical step, and a render
plays only settled ticks.
_Avoid_: final tick

**Grid**:
The sequence of ticks of one song, with the lanes serialized against each
other. In each musical step, each lane takes its turn, in lane index order.
_Avoid_: aligned song, timeline

**Turn**:
The ticks of a musical step in which one lane applies its changes, one change
for each tick.

**Waiting lane**:
A lane before its turn in the current musical step. It shows its settled lane
tick of the previous musical step, without its restrikes.

**Frozen lane**:
A lane after its turn in the current musical step. It shows its settled lane
tick until the musical step ends.

**Acting lane**:
The lane that changes at a tick. A tick has one acting lane or none.
_Avoid_: active lane (an active lane sounds)

**Named slot**:
The change slot of the acting lane that a tick names.

**Scheduler**:
The output heads that name the acting lane and its named slot.
_Avoid_: schedule head

**Lead-in**:
The synthetic first musical step of each song. In it, each lane names its
instrument in its turn, one lane for each tick.
_Avoid_: opening null tick, preamble

### The model

**Rim**:
The input map and the output map of the network, together: each part of the
network that is not the layer stack.
_Avoid_: readout (for the output map)

**Input rim**:
The input map of the network. It maps the io of the 16 lane ticks of a tick to
one vector of the layer stack.

**Output rim**:
The output map of the network. It maps one vector of the layer stack to the
logits of the 16 lane ticks of the next tick.
_Avoid_: readout

**Finger alphabet**:
The shared map between the key columns of one finger and a narrow code. Each
finger of each lane uses it.
_Avoid_: key embedding

**Lane alphabet**:
The shared map between the coded io of one lane tick and a lane code. Each lane
uses it.

**Rim copy**:
The prediction that each lane tick repeats itself. It reads the io as logits,
and its only parameters are a learnable scale for each column group.
_Avoid_: structural copy, copy (alone), hold predictor

**Temporal path**:
The part of the output rim that reads the layer stack. It predicts the changes
that the rim copy cannot predict.
_Avoid_: model path, delta path

**Rim gate**:
One of the two sigmoid weights that mix the temporal path and the rim copy, for
each column group of each lane.
_Avoid_: path gate, gate (alone)

**Rectified veto**:
A non-negative amount that the output rim subtracts from each sigmoid logit of
a lane tick. No rim gate scales it.
_Avoid_: silence gate

**Output head**:
One factor of the distribution of the next io, with its loss. Examples: the
note gate, the pitch class, the stack bit.
_Avoid_: head (alone)

**Note gate**:
The output head that tells whether a finger sounds. Other output heads tell
which key.
_Avoid_: gate (alone), on-bit

**Chained head**:
A pair of output heads in which the second head is conditional on the outcome
of the first. Examples: the octave given the pitch class, the instrument member
given the group, the named slot given the acting lane.
_Avoid_: product head

**Start latent**:
A class latent of the `Start` level. The start latents open each song, and the
output at the last one predicts the first tick.
_Avoid_: seed, start token, null tick

### Training and metrics

**Epoch**:
The training on one song: its windows, from the first window up to the window
cap.

**Window cap**:
The number of windows of a song that one epoch trains. The curriculum sets it.

**Curriculum**:
The rule that increases the window cap when the frontier reaches the frontier
threshold.

**Frontier threshold**:
The frontier value at which the curriculum increases the window cap.
_Avoid_: frontier gate

**Joint-correct**:
A lane tick in which each finger and the instrument are correct under argmax.

**Stacked**:
A changed tick whose own stack bit, or whose previous stack bit, is 1.

**Isolated**:
A changed tick that is not stacked.

**Frontier**:
The joint-correct rate of the stacked changed ticks times that of the isolated
changed ticks, without the lead-in.

**Voiced lane**:
A lane that sounds at one or more ticks of a window.

**Muted lane**:
A lane that sounds at no tick of a window.
_Avoid_: silent lane

### Generation

**Decode source**:
The rule that gives the next io tick of a decode from a logits tick. It is
sampled, greedy (argmax), or the real io of the song.
_Avoid_: decode mode

**Legality projection**:
The decode rule that keeps each predicted tick inside the grammar. Only the
acting lane changes, only in its named slot, and the named slot moves.
_Avoid_: cleaning (for this rule), constrained sampling

**Free run**:
A decode that feeds each predicted tick back as the next input.
_Avoid_: generation (alone)

**Render**:
A `.mid` file that a decode writes.

**Teacher-forced render**:
A render whose inputs are the real ticks of a song and whose outputs are the
predictions of the model.

**Ground-truth render**:
A render of the real ticks of a song, with no prediction.
_Avoid_: quantized song
