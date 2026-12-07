# Chained output heads

A key is a pitch class and an octave, and an instrument is a group and a member.
Two independent softmaxes give a rank-1 table. A model that hesitates between
C2 and D4 then puts the same mass on C4 and D2.

So each pair is a chained head: `P(a) · P(b | a)`. A correction table, selected by the outcome of the first
output head, adds to the logits of the second. The table starts at zero. The outcome
is the target in training and the drawn value in generation.

The same idea joins the scheduler to the content (`named_cond`). The scheduler
picks the acting lane, then the named slot given that lane. A correction,
masked to the named slot, then adds to the content logits of that slot.

- The chain rule is an identity. Two narrow chained softmaxes lose nothing to
  one wide softmax.
- The zero start gives the independent product first. Weight decay charges for
  each interaction that the data does not pay for.
- Without the scheduler → content chain, the content heads answer a marginal:
  "does finger f sound at the next tick?". For 15 lanes of 16 the answer is
  "it holds". Generation needs a conditional: "finger f changes, so to what?".

## Considered Options

- One flat softmax over all keys, or over all programs: a rare key or program
  owns one output column that almost no data trains.
- Independent factors: their product has phantom cross-terms when sampled.

## Consequences

- The drum lane keeps one flat softmax over the drum keys of the corpus. A drum
  number names a sound, not a pitch.
- A rare program gets the statistics of its group.
- The rank of a correction table limits how many patterns it can keep.
- The metrics report each factor next to the joint value, so a chart shows
  which output head of a chain is weak.
