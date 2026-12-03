# A codec-minimal io

The io carries only what a MIDI file gives: keys, restrikes, instruments, and
the columns of the grammar. No analyzer output goes into the io or the loss.
The pitch-class masks of `utils/frame_analysis` feed only a metric: the mass
that the pitch-class head puts inside the mask of the lane.

An analyzer column in the io is an embedding that goes through the io.
Generation then has to produce it too, and its errors are a second source of
drift. The in-mask metric shows whether the state finds the scale by itself.

## Considered Options

These are rejected:

- a scale (pitch-class set) column as an input
- a scale as a supervised output head
- holds that anticipate the scale
- a decode biased toward the mask

## Consequences

- The hand-frame and scale analysis stays in the diagnostics of
  `--stage sanity`.
