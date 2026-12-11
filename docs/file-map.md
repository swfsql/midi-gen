# File map

One line for each directory and each file whose name does not state what it
holds. Update this map in the same change that adds, deletes or renames a listed
file. A module with tests is `name/mod.rs` with a sibling `name/tests.rs`.

```text
src/
├─ lib.rs                the crate root: `Error`, `Precision`, the `DENY_NAN`/`DENY_INF` flags
├─ main.rs               the binary: `--stage ar` (training, inference) or `sanity` (slice census)
├─ _main/config/         the experiment configs, binary-only: `auto_regressive/a.rs`, `generation/a.rs`
├─ song/                 the MIDI data, from a `.mid` file to beat-relative `SliceSong`
│  ├─ slice/             `SliceConfig`, `SliceSong`, `SliceContextTracker`, `parse_smf`, `to_smf`
│  ├─ instruments/       program ↔ class tables, `MELODIC_GROUPS`, `DRUM_KEYS`, `DRUM_LANE`
│  └─ corpus/            load `*.mid` files from a corpus directory into `SliceSong`
├─ slice_ar/             the slice autoregressor: model, training and generation
│  ├─ model/             `SliceAr`, `EventEmbed`, `EventHeads`. `attention.rs`, `batch.rs`, `loss.rs`
│  ├─ train/             `TrainingConfig` and `trainer.rs` (length-bucketed full-song loop)
│  └─ generation/        `DecodeMode`, `rollout_song`, `render_teacher_forced_song`, MIDI export
├─ cli/                  `AppArgs`, the load and save of configs and records, the checkpoint prune
├─ train_harness/        the run lifecycle: `RunConfig`, resume, checkpoint, sentinel, runtime cap
├─ utils/                `get_sub_dir`, `create_artifact_sub_dir`
│  ├─ cache/             `broadcast_batch` and `blend_caches` over burn-stack's cache traversal
│  ├─ device/            the runtime dtype (`dev-f16`). Its tests pin the burn autodiff behaviour
│  └─ sanity.rs          the finite guards (`san`)
└─ integration/          end-to-end integration tests on tiny `SliceAr` models
scripts/                 `check.sh`, and the Python readers of a run (`scripts/README.md`)
docs/                    `adr/`, `agents/`, `notation.md`, `file-map.md`, `box.tsv`
run.sh                   the training restart loop that the user runs
cubecl.toml              `max_streams = 1`, against a VRAM leak
.scratch/                the issue tracker and design specs (`slice-ar/spec.md`)
```
