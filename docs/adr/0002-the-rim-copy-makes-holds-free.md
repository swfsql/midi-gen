# The rim copy makes holds free

Most lane ticks are holds: sustains, rests, and the lanes that wait or freeze on
the grid. The output rim adds the rim copy. The rim copy reads the io of the
current tick as the logits that give the same io again (`logit_view`). It
multiplies them by a learnable scale for each column group. Two rim gates for each column group mix the rim copy
with the temporal path.

The rim copy predicts each hold exactly from the first training step, and it
has almost no parameters. So the temporal path owes only the changes, and one
`d_model` vector can serve all 16 lanes. Without the rim copy, the temporal
path spends its capacity to learn the identity.

## Considered Options

- No rim copy: the temporal path learns the identity.
- A learned skip from the previous io (`prev_to_out`), and a learned delta on
  the rim copy (`combiner`). Both are optional terms beside the rim copy, not
  replacements for it.

## Consequences

- The input io and the output logits share one layout. A change of the io
  layout must keep `logit_view` a fixed map, column by column.
- The restrike columns of `logit_view` depend on the stack bit of the same io,
  because a restrike lives for one musical step.
- The rates over all lane ticks are almost free, so only the changed ticks
  measure the model (ADR-0011).
- At a release, the rim copy argues to hold the note. The rectified veto
  (ADR-0003) is the term that can oppose it.
