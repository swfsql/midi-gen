# No held-out split

The corpus has no test split and no validation split. All songs train.

The songs of the corpus do not have the same importance. A uniform random
holdout therefore measures the wrong thing. A later weight for each song (for
example, from its view count) can give the important songs more attention.

## Consequences

- No metric measures the quality on songs that the model did not train on.
- Do not propose a uniform validation split as a cheap measure of
  generalization.
