# A random lane order, with lane 9 as the drum lane

The lane order `LaneOrder::Random` draws a new order of the 15 non-drum lanes
each time it parses a song. Lane 9 never moves.

The sorted order (by instrument program) leaked a target. The parse sets the
first instrument of a channel from musical step 0, so the sort key is the instrument
that the lead-in names. The lane index was then a code for the target of the
instrument head. A random order removes the leak. The corpus is parsed again on
each pass, so the random order costs nothing.

Lane 9 is the drum lane by definition, not by convention. The io writer, the
drum mask of the loss, the sampler and the two MIDI writers read the drum lane
from the lane index alone. An order that moves lane 9 writes drum numbers as
pitch classes, with no error.

## Consequences

- The instrument targets of the lead-in are random, so the frontier does not
  include the lead-in (ADR-0011).
- The 15 non-drum lanes are exchangeable, so their lane blocks in the rim learn
  the same statistics. Tied blocks would give the same query to each lane, and
  all lanes would predict the same notes. `lane_address_rank` shares one
  bottleneck between the lanes instead.
- The sample song of the renders keeps the sorted order. Its renders then
  compare across checkpoints and runs.
