# SliceAr: Beat-Relative Slice Autoregressor

## Goal

Generate polyphonic multi-instrument MIDI songs of arbitrary duration from the corpus on an RTX 2060 within a 4.6 GB VRAM budget.

## Architecture Overview

A song is a sequence of beat-relative simultaneity **slices**.
Each slice holds a delta time and the sparse set of events that start at that timestamp.
The model separates intra-slice structure from temporal progression across three modules:

1. **Slice encoder**: a small bidirectional Transformer encodes the events of one slice, its delta time, and an optional active-harmony vector.
2. **Temporal stack**: a `burn-mamba` `Layers<Mamba3>` stack maps the slice sequence to temporal context vectors. It keeps `O(1)` recurrent state.
3. **Slice decoder**: predicts the next delta time from the temporal context. A small causal Transformer then emits the events of the next slice in canonical order.

## Data Representation

### Beat-Relative Timing

Each MIDI file normalizes to `PPQ = 24` ticks per quarter note from its header TPQN.
For a metrical header with ticks-per-quarter `tpqn`, beat tick `t = round(abs_midi_tick * 24 / tpqn)`.
This grid represents 8th, 16th, 32nd, dotted, and triplet subdivisions without jitter across songs of any TPQN or meter.

Each slice stores `delta` in `0..=48` ticks (up to two quarter notes).
A rest longer than 48 ticks splits into empty wait slices with `delta = 48` until the remainder fits in `0..=48`.
Slice 0 always has `delta = 0`.

### Events

Each event belongs to one of five kinds (`EventKind`):

- `0` (`End`): ends the event list of a slice.
- `1` (`Melodic`): `(instrument: 0..114, pitch: 0..128, duration: 0..40)`.
- `2` (`Drum`): `(drum_key: 0..65)`. General MIDI drum sounds are one-shot samples, so a drum hit has no duration.
- `3` (`Tempo`): `(tempo_bin: 0..48)`.
- `4` (`DrumKit`): `(kit: 0..7)`.

Melodic instruments index `NON_DRUM_PROGRAMS`.
Drum keys index `DRUM_KEYS`.
Drum kits index `DRUM_PROGRAMS`.
Durations quantize onto a 40-entry musical tick table spanning `1..=576` ticks (one 96th-note up to six whole notes).
Tempos quantize onto 48 log-spaced bins from `40.0` BPM to `240.0` BPM.

### Canonical Slice Ordering and Capping

Within one timestamp, events sort deterministically:

1. `Tempo` (at most one).
2. `DrumKit` (at most one).
3. `Drum` sorted by `drum_key`.
4. `Melodic` sorted by `(instrument, pitch)`.

Duplicate drum keys at the same timestamp collapse to one event. Melodic copies of one `(instrument, pitch)` at the same timestamp collapse to the longest copy. Export plays all copies on one channel, so only one copy can sound.

Generation masks every decoder head with this order (`canonical_after`), so a generated slice holds no duplicate and no out-of-order event.
When a timestamp exceeds `max_events_per_slice` (default `16`), it splits into consecutive slices.
Each continuation slice carries `delta = 0`.
No notes drop.

### Deterministic Causal Slice Context

Before slice `m` at beat tick `t_m = sum_{j<=m} delta_j`, `SliceContextTracker` builds a deterministic `372`-element context vector from slices `< m`:

- **Active harmony** (`128` floats): melodic pitches with `start < t_m < start + duration`.
- **Active and seen instruments** (`114 + 114` floats): melodic instruments sounding at `t_m`, plus melodic instruments played at least once in slices `< m`.
- **Beat phase** (`16` floats): `sin` and `cos` of `t_m` at beat periods `12, 24, 48, 72, 96, 144, 192, 384` ticks.

Independent A/B config knobs (`active_harmony`, `active_instruments`, `beat_phase`) project enabled segments into both encoder `cls` and decoder `ctx_m` (after `delta_m` is known).
Every segment derives deterministically from past emitted events in both training and generation.
It adds no output head and cannot drift.

### MIDI Export

A dynamic channel allocator maps each melodic instrument to MIDI channels `0..15`, keeping channel `9` for drums.
When a song uses more than 15 melodic instruments, the allocator reuses the oldest idle channel and emits a new `ProgramChange`.
Each melodic and drum note emits `NoteOn` at its slice tick and `NoteOff` at `start + duration`.
An overlapping onset on the same `(channel, key)` closes the earlier note first.

## Model Specification

### Shared Event Embedding (`EventEmbed`)

Each event maps to `d_inner` (default `256`):

- `Melodic`: `E_kind(1) + E_instr(i) + E_group(group(i)) + E_pc(p % 12) + E_oct(p / 12) + E_pitch(p) + E_dur(d)`.
- `Drum`: `E_kind(2) + E_drum(k)`.
- `Tempo`: `E_kind(3) + E_tempo(b)`.
- `DrumKit`: `E_kind(4) + E_kit(c)`.
- `End` / pad: `E_kind(0)`.

### Bidirectional Slice Encoder

For each slice, the encoder builds a sequence of length `1 + K`:

- Slot `0`: learned `cls` vector plus `E_delta(delta_m)` plus optional `active_harmony` projection.
- Slots `1..=K`: event embeddings, masked in attention where the slot is empty.

`n_enc_layers` (default `2`) Pre-LN bidirectional multi-head self-attention + SwiGLU (`GatedMlp`) blocks run over the `1 + K` slots.
Slot `0` is never masked, so empty wait slices stay finite.
Attention scores compute in `f32` for `f16` safety.
Slot `0` passes through `RmsNorm` and `Linear(d_inner -> d_model)` to produce slice vector `s_m`.

### Temporal Mamba-3 Stack

`burn-mamba` `Layers<Mamba3>` processes `[Start latents | s_0, ..., s_{M-2}]` with right-padding mask `pad_bm`.
The last start latent predicts slice `0` (seedless start).
Each slice vector `s_{m-1}` predicts slice `m`.

Default production stack settings:

- `n_layer = 10`, `d_model = 384`, `state_rank = 128` (power of two), `per_head_dim = 32` (`12` heads), `mimo_rank = 4`.
- `Complex2D` data-dependent state rotation (`rotation_range = 2.0`), `mlp_dim = Some(768)`, `MultiGate` with `4` streams, `start_latents = 4`.
- `SerialRecalculated`, `SingleSsd`, `chunk_len = 64`.

### Causal Slice Decoder

From temporal context `h_m` (`[B, M, d_model]`):

1. `delta_logits = W_delta(h_m)` (`49`-way categorical).
2. `ctx_m = proj_h(h_m) + E_delta(delta_m) + dec_ctx(context_m)` (`d_inner`).
3. Build decoder sequence of length `1 + K`: `[ctx_m, EventEmbed(e_{m,0}), ..., EventEmbed(e_{m,K-1})]` plus learned slot positional embeddings.
4. Run `n_dec_layers` (default `2`) Pre-LN causal multi-head self-attention + SwiGLU blocks, then `RmsNorm`, giving `u_{m,j}` for `j = 0..=K`.
5. Factored conditional output heads at each slot `j`:
   - `kind`: `5`-way softmax from `u`.
   - `Melodic`:
     - `instr`: `114`-way softmax from `W_instr(u) + broadcast_group(W_group(u))`.
     - `pitch | instr`: `u_p = norm(u + W_ci(E_instr + E_group))`, then `128`-way softmax from `W_pitch(u_p) + broadcast_pc(W_pc(u_p)) + broadcast_oct(W_oct(u_p))`.
     - `dur | instr, pitch`: `u_d = norm(u_p + W_cp(E_pc + E_oct + E_pitch))`, then `40`-way softmax from `W_dur(u_d)`.
   - `Drum`:
     - `drum_key`: `65`-way softmax from `W_drum(u)`. A drum hit has no duration.
   - `Tempo`: `48`-way softmax from `W_tempo(u)`.
   - `DrumKit`: `7`-way softmax from `W_kit(u)`.

## Loss and Calibration

The loss is the exact unweighted negative log-likelihood normalized by valid decoder slots:

- `loss = (sum_valid_slices NLL(delta) + sum_valid_slots NLL(slot)) / num_valid_slots`.

Each head computes `log_softmax` in `f32`.
No class reweighting (`pos_weight = 1`) distorts the learned distribution.
Metrics log per-head NLL, per-head argmax accuracy, NLL per slice, and NLL per note on plain (`inner()`) tensors in one `Transaction`.

## Training Pipeline

- Parse all corpus `.mid` files once at startup into `Vec<SliceSong>` in memory (~500 songs take a few megabytes).
- Each epoch shuffles songs and groups similar-length songs into mini-batches (`batch_size`, default `2`). Each batch right-pads to its longest song.
- Songs up to `max_window_slices` (default `768`) train in a single full-song forward and backward pass with `Balanced` gradient checkpointing.
- Longer songs split into overlapping consecutive windows (stride `window - 1`). Windows carry `Mamba3Cache` through `cache_detach`, and start latents fire only on window 0.
- No held-out split and no curriculum window cap.
- Periodic checkpoints save burnpack weights, optimizer state, and both seedless free-run and teacher-forced `.mid` renders (sampled and greedy).

## Checks

1. **MIDI round-trip**: parse synthetic and multi-tempo MIDI to `SliceSong` and export back to `.mid`. Check timing, tempo changes, drums, and overflow splitting.
2. **Forward-step parity**: tiny `SliceAr` `forward_temporal` matches `prime` + `step` slice by slice across chunk boundaries. Sequential slot decoding matches parallel teacher-forced decoding.
3. **Batch independence**: right-padded batch outputs match single-song outputs for every row.
4. **Autodiff and finite guards**: one training step produces finite loss and gradients on encoder, Mamba-3, and decoder parameters. Inference on `model.valid()` stays off autodiff.
5. **End-to-end generation**: `rollout_song` and `write_song_mid` write valid `.mid` files under both `Sampled` and `Greedy` decode modes.
