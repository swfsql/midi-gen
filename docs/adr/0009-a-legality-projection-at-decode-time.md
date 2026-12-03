# A legality projection at decode time

The scheduler and the content heads are separate draws from one logits tick.
The content heads predict a hold for most lanes. So a free decode often named a
slot that did not move. It also moved lanes that the scheduler did not name. The
decode therefore applies the legality projection to each predicted tick:

1. The scheduler draw names the acting lane and its named slot.
2. Each other lane feeds back its stored io and emits nothing.
3. The next io of the acting lane is its previous io, with only the named slot
   decoded again.
4. The named slot comes from the distribution of the model, with the one value
   that does not move it removed.

The grid names only a slot that moves, so "the named slot moves" is a property
of the grammar. The projection is correct whatever the model predicts. A false
event must then take the place of a real one: it cannot sound beside it.

## Considered Options

- Free sampling of each output head: the scheduler and the content disagree. The
  renders lost most events.
- Settle the musical step when the named slot cannot move: the song then plays
  too fast.

## Consequences

- When the named slot has no legal move, the tick is a hold with no acting
  lane. The musical step does not settle, because the stack bit answers about
  timing and the miss is about content.
- A real-io decode source is exempt: a real io names its own values.
- The instrument decode excludes its no-move value only where the lane already
  holds an instrument. This tick is also the only one that lifts the instrument
  lock of the MIDI writer.
- The scheduler → content chain (ADR-0004) trains the model toward the
  projection, so the projection corrects only a residual.
