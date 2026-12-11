# Tensor notation

A tensor name ends with a suffix that gives its shape (`delta_bmc`, `kind_nlc`,
`ev_kind_bmk`), backed by an `assert_eq!` on `.dims()`.

- Batch and slice axes: `b` (songs), `m` (slices), `n` (flattened `b * m`).
- Event and feature axes: `k` (`max_events`), `l` (`k + 1`), `d` (feature
  width), `s` (causal context), `c` (classes).
- Metric copies: a name ending with `_m` (`count_m`, `nll_m`) is a plain copy
  that feeds only metrics.

Burn's `Tensor<N>` carries only a rank because of the Dispatch backend.
