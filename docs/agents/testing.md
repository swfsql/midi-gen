# Test seams

`/mattpocock-skills:to-spec` and `/mattpocock-skills:tdd` agree the test seams of a change with the user. Propose seams from this table first. Propose a new seam only when no row fits the change.

| Seam | Tests | Catches | Misses |
|---|---|---|---|
| Song representation | The `tests.rs` of `src/song/{note_sequence,io,instruments,clock,corpus}/`, and `src/integration/data_pipeline.rs` | A wrong parse, finger, stack expansion, io, clock position or lane order | An error that only the aligned grid shows |
| Aligned grid | `src/auto_regressive/train/aligned/tests.rs`, `src/integration/ar_alignment.rs` | A wrong serialization of the lanes, a wrong freeze, or a wrong lane-tick overlay | An error that only the model input shows |
| Forward/step/prime parity | `src/auto_regressive/model/tests.rs` (for example `step_matches_the_chunked_forward_tick_by_tick`, `prime_then_step_matches_the_chunked_forward_under_start_latents`, `a_batched_step_keeps_its_rows_independent`), `src/utils/cache/tests.rs` | A chunked forward, a recurrent step and a prime that disagree, an error in the cache, or a batch row that leaks into another. The tiny configs (`tiny_config` in the model tests, `tiny_io_ar_config` in `src/integration/mod.rs`) use a chunk length of 2, so that the tests cross chunk boundaries and the padding of the scan | A bug that all three calls share |
| Output heads and metrics | `src/loss/tests.rs`, `src/integration/ar_regression.rs`, `src/integration/oracle_metrics.rs`, `src/integration/tail_fill.rs` | A loss, a weight, a mask or a metric that differs from its hand-derived value (the header of `src/auto_regressive/model/regression.rs`), or a tail-fill tick that has weight | Whether the weights train well |
| Training windows and the run harness | `src/auto_regressive/train/tests.rs`, `src/integration/training_step.rs` (for example `a_cache_carries_across_two_trained_windows`), the two backward tests of `src/integration/ar_regression.rs`, `src/train_harness/tests.rs`, `src/cli/tests.rs` | A wrong window stride or start-latent offset, a backward that fails, a model that cannot memorize one window, or a broken checkpoint or resume rule. The backward tests train under `Balanced`, as the binary trains: an autodiff device with gradient checkpointing (`balanced_device` in `src/integration/mod.rs`), with their windows built plain, as the trainer builds them. So they also catch a forward input with another checkpointing strategy. The two-window test carries the cache from the first window to the second through the carry of the trainer (burn-stack's `cache_detach`). It catches a carry that loses the strategy, keeps the graph of the previous window, or gives the next window a fresh cache | Whether a whole song trains |
| Decode and generation | `src/sampling/tests.rs`, `src/auto_regressive/generation/tests.rs`, `src/integration/generation_clean.rs` | A decode that breaks the legality projection. A rollout whose fed-back lane ticks differ from the aligned grid. A chunked teacher-forced span that differs from the recurrent steps | What a free run sounds like |
| Burn behaviour pins | `mod int_and_bool_carry_the_autodiff_context` in `src/loss/tests.rs` (int and bool tensors carry the autodiff context, so a cast to float stays on autodiff, and a take-down before the argmax or the comparison keeps it plain), `src/utils/device/tests.rs` (`inner_takes_an_autodiff_tensor_down`, `inner_returns_a_plain_tensor_unchanged`, and that a `Transaction` must be homogeneous) | A change of the burn 0.22.1 autodiff behaviour that the Code rules of `CLAUDE.md` depend on | Another change of burn |

## Expected values

An expected value comes from a source outside the code under test:

- A formula of the module header of the code under test, derived by hand. The headers of `src/auto_regressive/model/mod.rs` (the forward) and `src/auto_regressive/model/regression.rs` (the loss and the metrics) are the math reference. Examples: BCE at logit 0 is `ln 2`, and the NLL of a uniform `n`-way softmax is `ln n`. Never pin the value that the code returns.
- A small song that you build in memory with the helpers of `src/integration/mod.rs`, so that you can count its ticks by hand. The header of that file also gives the test hints: the devices, the toy io layouts and the read-back.

## A test that cannot fail first

A test fails first, before the change that it checks. A change of a signature can need the new code before the test compiles, so the test passes at its first run. Then break the new code once for each such test, and run the test. It must fail. Undo each break. The **Mutation result** under `## Comments` of the ticket gives each break and each test that it failed.

## Outside the seams

- A claim about training quality (for example, "this knob learns faster", or the gain of a dependency bump) has no test seam. A training run answers it. Only the user runs it, on CUDA.
- What a render sounds like has no test seam. `scripts/midi_stat.py --against` scores a render against the ground truth.
- The tests run on flex. Before each commit, `scripts/check.sh` runs them, and it also checks that the `dev-f16` and CUDA feature sets compile with no warning. Only a run of the user shows three things: a CUDA-only failure, the VRAM peak and the host-RAM leak. Keep the VRAM peak at or below ~4.6GB.
- `run.sh` starts a training run, so only the user runs it. An agent checks it with `bash -n run.sh`.

## Run gates

A ticket can depend on a training run. Only the user runs it. A ticket with a run gate states:

- `BASE`: the run directory (`<artifacts>/<name>--NNN`) to compare with, and the commit that it ran.
- The series: the TensorBoard tags (for example `joint/changed`, `curriculum/frontier`, `note_on/false_ons`), and the training step at which to compare them.

After the run, read both runs with `scripts/tb_read.py`, and score their renders with `scripts/midi_stat.py --against`. Copy the numbers into a **Run result** under `## Comments` of the ticket.

- Compare the changed-tick series, not the hold-inflated ones: `joint/changed`, not `joint/unmasked`.
- One run on each side does not show the noise of a run. A run gate on a small difference needs a second run of `BASE`.
