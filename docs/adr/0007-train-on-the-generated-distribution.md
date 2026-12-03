# Training only on the generated distribution

The training data is the corpus as it is. There is no synthetic phase, no
augmentation and no relabeled data.

The model is the generator, and no second model protects it from its training
data. So each synthetic input is both an optimization choice and a statement
about the output distribution: the model learns to emit what it trains on.
Before you add a phase or an augmentation, ask: "Do I accept this in the
generated songs, at this rate?"

## Considered Options

- A synthetic instrument phase, with uniform openings over all programs. It
  fixed an optimization problem of the removed VQ-VAE stage, where a
  reconstruction model never chose its inputs. It is removed.

## Consequences

- The parameterization covers a rare class, not a drill. A rare program learns
  from its group (ADR-0004).
- A class that the corpus never uses must never be emitted. Its output weights
  can decay, and that is correct.
