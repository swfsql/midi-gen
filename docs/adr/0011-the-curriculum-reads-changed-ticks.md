# The curriculum reads only the changed ticks

The curriculum increases the window cap of a song only when the frontier
reaches the frontier threshold. The frontier is the joint-correct rate of the
stacked changed ticks times that of the isolated changed ticks. It does not
include the lead-in. The curriculum never reads the rates over all lane ticks.

- The rim copy (ADR-0002) makes holds almost free, so the rates over all lane
  ticks are high from the start. They do not show what the model learned.
- Under a random lane order (ADR-0006), the instrument targets of the lead-in
  are random draws from the instruments of the song. The model cannot predict
  them. Each first window holds the whole lead-in. So these targets kept the
  frontier of the first window below each useful threshold, and no song
  passed its first window.

## Consequences

- The lead-in stays in the loss with its full weight. The chart
  `joint/changed/lead_in` reports it. Expect it to be low.
- An empty population reads 1.0 with a count of 0, and the frontier then reads
  only the other factor. Isolated changed ticks are rare (ADR-0001), so the
  stacked rate usually decides.
