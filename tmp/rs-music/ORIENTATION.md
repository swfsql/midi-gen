# Orientation: RuneScape Music Generation (`tmp/rs-music/`)

This file orients any fresh or compacted session on the goals, constraints, current architecture, corpus facts, evaluation tooling, and compute environment for `midi-gen`.

Read this file first for **goals, constraints, code layout, and tooling**, then read [notes.md](notes.md) for **measured baselines and diagnosis**, and [handoff.md](handoff.md) for **active priorities and next experiments**.

---

## 1. Mission & Core Constraints

- **Goal**: Generate genuinely great, enjoyable, **RuneScape-like polyphonic multi-instrument MIDI music**. Human listening quality by ear is the ultimate judge, backed by rigorous quantitative validation metrics.
- **Total freedom & breakage power**: Persisted configs, checkpoints, data representation, training pipeline, and model architecture can all be redesigned when justified by evidence.
- **Model size**: Relatively small — **~10M–100M parameters** (current `SliceAr` is `~21.2M` params).
- **Architecture preference**: Prefer **Mamba** (`burn-mamba` / `Mamba3`) as the core temporal building block.
- **Non-ending songs (hard inference constraint)**: Every block must have **finite `O(1)` space** at inference so songs can stream indefinitely without unbounded KV/state growth.
  - Mamba-3 along the time axis is `O(1)` state.
  - Intra-slice self-attention (`1 + K` slots per slice) is `O(1)` in time.
  - Any future hybrid block (e.g., sliding-window attention or H-Net with Mamba) must preserve bounded state.

---

## 2. Corpus, Artifacts, and Sibling Repos

- **Repo**: `/shared/projects/midi-gen` (current branch `neon`, HEAD `8a7444f`, `v0.11.0`).
- **Corpus**: `/shared/data/runescape/` — **415 `.mid` files** (17 MB raw, 3.4 MB gzipped; uploaded once to private Kaggle dataset `swfsql/rs-midi-corpus`). All 415 files linked to `tmp/OldScapeMusic-statistics.html` in `tmp/rs-music/corpus_stats.json` (0 unmatched!).
  - Stratified 24-song validation split (`tmp/rs-music/val_split.json`): **391 train** (`485,409` slices) / **24 val** (`29,528` slices, 5.7%): 4 Tier-S (ranks ≥ 9; keeps top-8 icons in train), 6 Tier-A, 7 Tier-B, 7 Tier-C. Default held-out listening song: `runescape-garden.mid` (#22, Tier S, 707 slices, 12 voices).
  - Slices per song (`PPQ = 24`, `K = 12`): min `118`, p50 `1,354`, p90 `3,610`, p95 `3,948`, max `4,778` (387/414 songs exceed 512 slices).
  - Melodic voices `(channel, program)` per song: p50 `11`, p90 `14`, max `16`.
  - Doubling: `21.7%` unison + `17.2%` octave-doubled melodic notes across voices at the same tick.
  - Dropped controls in current representation: note velocity, `CC7`/`CC11` volume, pitch bend, `CC1` modulation, pan.
- **Artifacts root**: `/shared/artifacts/` (user periodically cleans up old directories).
  - Existing runs: `SLICE-003` (old parser + `instr_seen`), `SLICE-004` (fixed parser, no roster), `SLICE-005` (roster step + 16-way voice pointer, window-0 only, `e59-it11560`).
- **Sibling repos** (read-only from here; changes start as tickets in their `.scratch/` unless authorized):
  - `/shared/projects/burn-mamba` — pinned in `Cargo.toml` at `rev = "e957f28f"` (`burn-stack` `480da53`), unlocking fractional `Quaternion4D`/`Rotor4D` (`rotation_fraction ∈ (0.0, 1.0]`), virtual layers (`n_virtual_layers` + `untied`), and H-Net `RouterKind::{DeltaMlp, MlpPredictor, ScaledCosine}`, `gated_dechunk`, `width_proj`.
  - `/shared/projects/burn-stack` — re-exported by `burn-mamba`; `hybrid` branch is under design for SWA/softmax attention blocks.
  - Reference sibling workflow: `/shared/projects/burn-mamba/examples/hnet-stories/tmp/1m-b/` (stronghold doc pattern, Kaggle `T4 × 2` and Colab `L4`/`T4` queue runners).
  - Reference papers: `/shared/projects/papers/hnet/cartesia/md/part-1.md` & `part-2.md`.

---

## 3. Current Architecture (`SliceAr`, v0.10.0)

Pipeline (`src/slice_ar/model/mod.rs`, spec in `.scratch/slice-ar/spec.md`):

1. **Data (`src/song/slice/mod.rs`)**:
   - Beat-relative grid `PPQ = 24`; `delta ∈ 0..=48` (empty wait slices split longer rests); `max_events_per_slice = 12` (overflow splits with `delta = 0`).
   - Voices: `(channel, instrument)` numbered `0..16` in first-onset order; prefix `Roster([Option<u8>; 16])` declared at step `0` (the **roster step**, before slice `0`).
   - Events in canonical order: `Tempo(48)` → `DrumKit(7)` → `Drum(65)` (no duration) → `Melodic(voice: 16, pitch: 128, dur: 40)`.
   - Deterministic `SliceContextTracker` (`SLICE_CONTEXT_DIM = 160`): `active_harmony` (`128` sounding pitches) + `active_voices` (`16` currently sounding voices, no latch) + `beat_phase` (`16` sin/cos at periods `12..384` ticks).
2. **Bidirectional Slice Encoder (`d_inner = 256`, `2` Pre-LN Transformer blocks, `4` heads, SwiGLU `512`)**:
   - Encodes `[cls + E_delta + enc_ctx, EventEmbed(e_0..e_{K-1})]` → `enc_norm` → `Linear(256 -> 384)`.
   - Roster step encodes `[cls + roster_token + E_delta(0) + enc_ctx(0), voice_keys(0..16)]` with inactive voices masked.
3. **Temporal Stack (`burn-mamba` `Layers<Mamba3>`)**:
   - `10` layers, `d_model = 384`, `state_rank = 128`, `per_head_dim = 32` (`12` heads), `mimo_rank = 4`, `Complex2D` (`rotation_fraction = 1.0`), `mlp_dim = 768`, `MultiGate` (`4` streams), `4` start latents, `SerialRecalculated` `SingleSsd` `chunk_len = 64`.
4. **Causal Slice & Roster Decoder (`2` shared causal Transformer blocks, `d_inner = 256`)**:
   - Predicts `delta` from `h_m`, then runs causal attention over `[proj_h(h_m) + E_delta(delta_m) + dec_ctx, e_0..e_{K-1}]`.
   - Factored heads: `kind(5)`, 16-way voice pointer (`W_q(u)·key(v)/sqrt(d)` masked to active roster), `pitch | voice` (`128` + `12` pc + `11` oct), `dur | voice, pitch` (`40`), `drum(65)`, `tempo(48)`, `kit(7)`, and `roster(115)` from the last start latent.
   - Loss: exact unweighted NLL over all 9 heads divided by `(valid_slots + roster_positions)`.
5. **Generation (`src/slice_ar/generation/mod.rs`)**:
   - Masks every head with `canonical_after` + active roster voices, guaranteeing zero duplicates, canonical ordering, and zero out-of-roster instruments.

---

## 4. Compute Environment & Safety Rules

- **Local GPU**: NVIDIA GeForce RTX 2060 (**6 GiB total**, **~4.6 GB VRAM cap** for `midi-gen` training; `cubecl.toml` pins `max_streams = 1` against a VRAM leak; `run.sh` restarts every `2h` via `max_runtime_secs = 7200` against a host RAM leak). **User runs local GPU jobs** so they can stop/resume freely.
- **Cloud compute (agent-invoked!)**:
  - **Kaggle `T4 × 2`** (`~15 GB` VRAM × 2): wired under `tmp/rs-music/kaggle/` (`kg.sh`, `upload_corpus.sh`, `kpush.sh`, `kpull.sh`, `runner.py`, kernel `swfsql/rs-music-runner`, corpus dataset `swfsql/rs-midi-corpus`).
  - **Colab `T4` (preferred)** (`~15 GB` VRAM): wired under `tmp/rs-music/colab/` (`gdrive.py`, `qpush.py`, `qpull.py`, `run_queue_fg.py`; Drive cache under `rs-music/{bin,corpus,out}` via local gitignored `.gdrive/` by path only; always prefer `--gpu T4` over `L4` for CU efficiency).
  - **Full-song single-window bucketing (`v0.12.0`)**: `length_buckets = [512, 768, 1024, 1536, 2048, 3072]` with `batch_slices = 2048..3072` fits **100% of all 391 train songs** (max `2,969` steps) into a single unbroken full-song backprop window at `~84%` padding efficiency on a 15 GB T4!
- **Credential hygiene**: NEVER read or print any Kaggle tokens or Google Drive OAuth files (`.gdrive/*`, `/shared/projects/burn-mamba/.kaggle/access_token`). Only pass by path inside wrapper scripts.
- **Repo & Stronghold git rules (from `AGENTS.md` & `CODING_STANDARDS.md`)**:
  - Run `scripts/check.sh` before every commit; tests run on `flex` only (never pass `backend-cuda` to tests).
  - Never run `cargo fmt`; edit files only with Edit/Write tools.
  - Bump minor version in `Cargo.toml` on breaking persisted config/record/CLI changes.
  - **Keep `tmp/rs-music/` tracked in git** (docs, scripts, configs, stats reports, small summaries/metrics) so Web agents can read them on GitHub; keep heavy artifacts ignored (`bin/`, `runs/`, `kaggle/out/`, `colab/out/`, raw caches, credentials).

---

## 5. Stronghold Tools (`tmp/rs-music/`)

- `parse_stats.py` → `corpus_stats.json`: links all 415 `.mid` files to `tmp/OldScapeMusic-statistics.html` (meme-discounts Sea Shanty 2) + MIDI density metrics.
- `make_split.py` → `val_split.json`: builds the deterministic tier-and-length stratified 24-song val split and 415-song tier map (`0=S, 1=A, 2=B, 3=C`).
- `gen.py <name> [key=val ...]`: generates `cfg/<name>/{model,training}_config.json` for `SliceAr` v0.11.0.
- `run_one.sh <run> <cfg> [corpus] [src_run]`: runs one job inside `runs/<run>` with `cubecl.toml`.
- `summ.py [runs...]`: prints val NLL, Tier-S val NLL, per-head val NLLs, and wall time from `ar-metrics.jsonl`.
- `kaggle/{kpush.sh, kpull.sh, kg.sh, kqueue.txt}`: pushes & pulls 2-GPU parallel batches on `swfsql/rs-music-runner`.

---

## 5. Key Scripts & Commands

```bash
scripts/check.sh                                                # full 6-step repo check (flex/f16/cuda check, lint, tests)
scripts/slice_eval.py /shared/artifacts/<RUN> --corpus /shared/data/runescape --song /shared/data/runescape/runescape-harmony.mid --last 10
scripts/tb_read.py /shared/artifacts/<RUN>/ar-tensorboard       # summarize TensorBoard scalars
scripts/tb_read.py /shared/artifacts/<RUN>/ar-tensorboard --trend loss/total/total loss/song/per_note
cargo run --release -- --stage sanity --artifacts-path /tmp/san --corpus /shared/data/runescape
```
