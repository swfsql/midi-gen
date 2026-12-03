# Moving-hand fingers

Each lane gives each sounding key to one finger. The assignment
(`assign_moving_hand_fingers`) is an offline layout that moves the fingers as
little as possible. It then relabels the fingers so that the finger index
follows pitch. A resting finger keeps its last key.

The block is stateful. When each finger keeps its key across rests, the state
changes little from tick to tick. Against a causal sticky assignment, this
layout moved the fingers much less, replaced them much less, and trained
faster. The greedy assignment is almost causal.

## Considered Options

- A sorted layout (the finger is the rank of the key in the chord): each new
  note moves many fingers.
- A sticky assignment: causal, but more movement. Generation uses it as the
  fallback for its streaming encode.
- An exact min-cost assignment: not causal over the whole song. It adds label
  noise and leaks the future into the targets.

## Consequences

- The register bands leave most (finger, octave) pairs with little data, so
  all fingers share one finger alphabet.
- More fingers cost io width for each lane, and the io width counts against the
  VRAM limit.
