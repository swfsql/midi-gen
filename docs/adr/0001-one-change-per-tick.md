# One change per tick, with the lanes serialized

A musical step can change many fingers in many lanes at once. The grid
serializes each musical step into one tick for each change. Each lane takes its
turn in lane index order, and each tick moves one change slot of one lane. The
stack bit tells whether more ticks of the musical step follow. The lead-in is
the first musical step under the same rule.

We chose this because it makes the io a command grammar:

- Each tick is one atomic command, so the work of the network for each tick is
  small. Most lane ticks are holds, and the rim copy (ADR-0002) predicts them.
- The output heads are independent distributions for each finger, the
  instrument and the stack bit. This product is correct only because at most
  one of them moves at a tick. Two changes at one tick need a joint
  distribution over chords.
- The block is stateful. A run of single changes keeps the state continuous,
  where a chord is one large jump.
- The serialization across lanes makes the choices of the 16 lanes in one
  musical step an autoregressive chain. Without it, the lanes are independent
  draws from one state. This matters most in the lead-in, where no state
  conditions the lanes yet.

## Considered Options

- One tick for each musical step, with a joint distribution over chords: too
  wide to sample from factored output heads.
- One change per tick inside each lane, with the 16 lanes independent at a
  tick. The lanes of a tick were then a product of marginals.

## Consequences

- A musical step spans one tick for each of its changes, so the grid length
  differs for each song. A batch holds one song.
- The clock advances once for each musical step, not for each tick.
- The stack bit is the same on all lanes. So a changed tick is isolated only
  when its musical step has one change in the whole song arrangement, and
  isolated ticks are rare.
- A render plays only the settled ticks.
