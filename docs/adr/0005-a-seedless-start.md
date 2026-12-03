# A seedless start from start latents

The network needs a state before the first tick of a song. Each song opens on
`k` start latents (burn-stack class latents of the `Start` level). They go in
below the input rim, so they are not ticks and carry only state. The output at
the last start latent predicts the first tick of the grid. There, the rim copy
reads the pre-song io.

- The first tick is a supervised target like each other tick.
- Generation needs no input from a song: it primes, then steps.
- Each tick of the grid is a target. No null tick opens the grid.

## Considered Options

- A seed: real ticks of a song, given to generation. A free run then depends on
  a song.
- A fixed null tick at the start of the grid: an input that is never a target.

## Consequences

- This repo carries one set of class-latent cursors for each sequence: one for
  each epoch in training, one for each song in a decode. The latents then fire
  once, at the start of the song.
- The first window of a song has one more prediction than the other windows.
- `start_latents = 0` is the A/B control. The first tick is then an input only.
