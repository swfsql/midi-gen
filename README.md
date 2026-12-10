# midi-gen

`midi-gen` generates MIDI songs with a Mamba-3 autoregressor on
[Burn](https://github.com/tracel-ai/burn). It reads one tick of all 16 MIDI
channels and predicts the io of the next tick. The Mamba-3 block comes from
[`burn-mamba`](https://github.com/swfsql/burn-mamba).

## How it works

The model reads one tick of all 16 lanes in
[codec-minimal io](docs/adr/0008-a-codec-minimal-io.md) and predicts the io
logits of the next tick. Each musical step serializes into
[one change per tick](docs/adr/0001-one-change-per-tick.md), with
[moving-hand fingers](docs/adr/0012-moving-hand-fingers.md) and a
[random lane order](docs/adr/0006-a-random-lane-order.md). On the output rim,
the [rim copy](docs/adr/0002-the-rim-copy-makes-holds-free.md) predicts holds, a
[rectified veto](docs/adr/0003-a-rectified-veto.md) releases notes, and
[chained output heads](docs/adr/0004-chained-output-heads.md) predict keys,
instruments and named slots.
[Start latents](docs/adr/0005-a-seedless-start.md) open each song without real
song input. Training uses
[the corpus as it is](docs/adr/0007-train-on-the-generated-distribution.md) with
[no held-out split](docs/adr/0010-no-held-out-split.md), and the
[curriculum reads changed ticks](docs/adr/0011-the-curriculum-reads-changed-ticks.md).
At decode time, a
[legality projection](docs/adr/0009-a-legality-projection-at-decode-time.md)
keeps each free run inside the stacked grammar.

## Build and run

Build the CUDA binary:

```bash
cargo build --release --features "backend-cuda,fusion"
```

Train with [`run.sh`](run.sh) in a restart loop:

```bash
./run.sh <artifacts-dir> <corpus-dir>
```

`run.sh` builds the CUDA release binary, copies it with [`cubecl.toml`](cubecl.toml)
into `<artifacts-dir>`, and runs `--stage ar --training` in a loop. After
`max_runtime_secs`, training stops right after a checkpoint so each restart
frees leaked host RAM and resumes from disk. The loop stops on a non-zero exit
or when training writes `ar-COMPLETE` after all `num_epochs`.

Run inference on a trained directory to write `.mid` renders into
`<artifacts-dir>/inference/`:

```bash
cargo run --release --features "backend-cuda,fusion" -- \
  --inference --artifacts-path <artifacts-dir>
```

## Corpus

Stages that read songs take `--corpus <dir>`: `--training`, `--lane-diag`, and
`--stage sanity`. The reader loads `*.mid` files directly inside `<dir>` and
skips subdirectories. The default training config sets `sample_song_file` to
`runescape-harmony.mid` inside `<dir>`. Place that file in `<dir>`, or change
`sample_song_file` in the training config.

## Inspect a run

[`scripts/README.md`](scripts/README.md) documents the read-only Python tools for
TensorBoard logs, `.bpk` checkpoints, `.mid` renders, `--lane-diag` dumps, and
corpus checks.

## Docs

- [`GLOSSARY.md`](GLOSSARY.md): project terms for songs, ticks, the model,
  training, and decodes.
- [`docs/adr/`](docs/adr/): architecture decisions (`0001` through `0012`).
- [`CLAUDE.md`](CLAUDE.md): build commands, coding rules, and file map.
- [`BACKLOG.md`](BACKLOG.md): open work, measured evidence, and history decoder.
- [`scripts/README.md`](scripts/README.md): Python inspection tools for runs and
  the corpus.
- [`docs/agents/`](docs/agents/): test seams, domain rules, and review workflow.
- [`docs/box.tsv`](docs/box.tsv): sibling repositories for local development.
