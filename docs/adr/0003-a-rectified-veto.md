# A rectified veto, not a multiplicative gate

The rim copy holds a sounding note with a large logit, and the temporal path
reaches that logit only through its rim gate. So the network needs a term that
can release a note against a fully open rim copy. The output rim subtracts the
rectified veto, `softplus(veto_proj(q))`, from each sigmoid logit of a lane
tick: each note gate, each restrike bit, and the stack bit. It reads the query
of the lane, and no rim gate scales it. The note gate and the restrike bit of a
finger have separate veto columns. The weights start at 0 and the bias at −2.

- **Additive and rectified.** A multiplicative gate `σ ∈ (0, 1)` can only move
  a logit toward 0, and `σ(0) = 0.5` is maximum doubt, not silence. On a
  resting finger it increased the probability of a note. The veto is near 0
  most of the time, has no upper limit, and can push a logit past the boundary.
- **One direction, outside the rim gates.** It is the one term that can oppose
  a fully open rim copy. A term with two directions on the note gate column
  would take that column out of the rim gates. The free holds of the rim copy would
  then go too.
- **It reads the state, not the previous io of the lane.** An onset in one lane
  can bleed into a lane that holds. The cause is the other lane, and only the
  state knows it.
- **Separate columns.** The note gate and the restrike bit are different
  predicates over different lane ticks. One shared value would let the many
  sustains push the veto up on a correct note.
- **No output scale.** In the left tail of `softplus`, the value and the
  gradient are the same number. An output scale that starts at 0 would cost as
  much gradient as it buys.

## Considered Options

- A multiplicative silence gate on the combined rim output: removed, for the
  reasons above.
- An additive term with two directions and no rim gate: it takes the column out
  of the rim gates.

## Consequences

- The veto writes zeros over the softmax columns, where a constant shift
  changes nothing.
- `silence_veto = false` is the A/B control.
