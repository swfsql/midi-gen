# midi-gen

`midi-gen` generates polyphonic multi-instrument MIDI songs with a beat-relative
Mamba-3 slice autoregressor (`SliceAr`) on [Burn](https://github.com/tracel-ai/burn).
The Mamba-3 temporal stack comes from
[`burn-mamba`](https://github.com/swfsql/burn-mamba).

## How it works

Each MIDI file parses into beat-relative simultaneity **slices** at `PPQ = 24`
ticks per quarter note. Each slice holds a delta time (`0..=48` ticks) and a
canonically sorted list of events (`Tempo`, `DrumKit`, `Drum`, and `Melodic`).
Melodic notes carry quantized durations. Drum hits carry no duration.

The model separates intra-slice structure from temporal progression:

1. **Slice encoder**: a small bidirectional Transformer encodes the events of
   one slice, its delta time, and an optional deterministic active-harmony
   vector.
2. **Temporal stack**: a `burn-mamba` `Layers<Mamba3>` stack maps the slice
   sequence to temporal context vectors with `O(1)` recurrent state.
   [Start latents](docs/adr/0005-a-seedless-start.md) open each song without
   seed input.
3. **Slice decoder**: predicts the next delta time, then runs a small causal
   Transformer with factored conditional heads to emit the events of the next
   slice.

Training optimizes exact unweighted negative log-likelihood over full-song
length-bucketed mini-batches with [no held-out split](docs/adr/0010-no-held-out-split.md).
Songs longer than `max_window_slices` split into overlapping consecutive windows
that carry Mamba-3 caches through `cache_detach`.

## Build and run

Build the CUDA binary:

```bash
cargo build --release --features "backend-cuda,fusion"
```

Run a corpus slice census without training:

```bash
cargo run --release -- --stage sanity --artifacts-path /tmp/sanity --corpus <corpus-dir>
```

Train with [`run.sh`](run.sh) in a restart loop:

```bash
./run.sh <artifacts-dir> <corpus-dir>
```

`run.sh` builds the CUDA release binary, copies it with [`cubecl.toml`](cubecl.toml)
into `<artifacts-dir>`, and runs `--stage ar --training` in a loop. After
`max_runtime_secs`, training stops right after a checkpoint. Each restart frees
leaked host RAM, and training resumes from disk. The loop stops on a non-zero
exit or when training writes `ar-COMPLETE` after all `num_epochs`.

Run inference on a trained directory to write `.mid` renders into
`<artifacts-dir>/inference/`:

```bash
cargo run --release --features "backend-cuda,fusion" -- \
  --inference --artifacts-path <artifacts-dir>
```

## Corpus

`--training` and `--stage sanity` read songs and take `--corpus <dir>`. The
reader loads `*.mid` files directly inside `<dir>` and skips subdirectories. The
default training config sets `sample_song_file` to `runescape-harmony.mid`
inside `<dir>` unless you change that field.

## Docs

- [`GLOSSARY.md`](GLOSSARY.md): project terms for songs, slices, the model,
  training, and renders.
- [`AGENTS.md`](AGENTS.md): build commands, coding rules, and file map.
- [`.scratch/slice-ar/spec.md`](.scratch/slice-ar/spec.md): design specification
  of `SliceAr`.
- [`docs/adr/`](docs/adr/): architecture decisions.
- [`BACKLOG.md`](BACKLOG.md): open work and measured evidence.
- [`scripts/README.md`](scripts/README.md): Python inspection tools for runs and
  the corpus.
- [`docs/agents/`](docs/agents/): test seams, domain rules, and review workflow.
- [`docs/box.tsv`](docs/box.tsv): sibling repositories for local development.
