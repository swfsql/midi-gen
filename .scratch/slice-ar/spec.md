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

### Roster and Voices

A **voice** is one melodic `(channel, instrument)` pair of the source file. `parse_smf` numbers the voices in first-onset order, up to `MAX_VOICES = 16` (the corpus max is `16`, p50 `11`, p90 `14`). Two channels that play one instrument are two voices, and a program change on a channel starts a new voice. Past 16 voices, a new pair uses the first voice with the same instrument, or its notes drop with a warning.

The **roster** (`Roster`) holds `[Option<instrument>; 16]`: the instrument of each voice, or `None` for an inactive voice. `parse_smf` writes the active voices as a prefix `0..n`. The model reads and writes only prefix rosters.

A song is a sequence of **steps**: step `0` is the **roster step**, and step `i >= 1` is slice `i - 1`. The roster step holds no slice.

### Events

Each event belongs to one of five kinds (`EventKind`):

- `0` (`End`): ends the event list of a slice.
- `1` (`Melodic`): `(voice: 0..16, pitch: 0..128, duration: 0..40)`. The roster gives the instrument of the voice.
- `2` (`Drum`): `(drum_key: 0..65)`. General MIDI drum sounds are one-shot samples, so a drum hit has no duration.
- `3` (`Tempo`): `(tempo_bin: 0..48)`.
- `4` (`DrumKit`): `(kit: 0..7)`.

Roster instruments index `NON_DRUM_PROGRAMS`.
Drum keys index `DRUM_KEYS`.
Drum kits index `DRUM_PROGRAMS`.
Durations quantize onto a 40-entry musical tick table spanning `1..=576` ticks (one 96th-note up to six whole notes).
Tempos quantize onto 48 log-spaced bins from `40.0` BPM to `240.0` BPM.

### Canonical Slice Ordering and Capping

Within one timestamp, events sort deterministically:

1. `Tempo` (at most one).
2. `DrumKit` (at most one).
3. `Drum` sorted by `drum_key`.
4. `Melodic` sorted by `(voice, pitch)`.

Duplicate drum keys at the same timestamp collapse to one event. Melodic copies of one `(voice, pitch)` at the same timestamp collapse to the longest copy. Export plays all copies on one channel, so only one copy can sound.

Generation masks every decoder head with this order (`canonical_after`), so a generated slice holds no duplicate and no out-of-order event. The voice head is also masked to the active roster voices.
When a timestamp exceeds `max_events_per_slice` (default `16`), it splits into consecutive slices.
Each continuation slice carries `delta = 0`.
No notes drop.

### Deterministic Causal Slice Context

Before slice `m` at beat tick `t_m = sum_{j<=m} delta_j`, `SliceContextTracker` builds a deterministic `160`-element context vector from slices `< m`:

- **Active harmony** (`128` floats): melodic pitches with `start < t_m < start + duration`.
- **Active voices** (`16` floats): voices with a note sounding at `t_m`. No flag latches: a voice flag clears when its last note ends.
- **Beat phase** (`16` floats): `sin` and `cos` of `t_m` at beat periods `12, 24, 48, 72, 96, 144, 192, 384` ticks.

The roster step sees the snapshot of an empty song at `t = 0`.

Independent A/B config knobs (`active_harmony`, `active_voices`, `beat_phase`) project enabled segments into both encoder `cls` and decoder `ctx_m` (after `delta_m` is known).
Every segment derives deterministically from past emitted events in both training and generation.
It adds no output head and cannot drift.

### MIDI Export

A dynamic channel allocator maps each voice to MIDI channels `0..15`, keeping channel `9` for drums, and writes the roster instrument of the voice as its `ProgramChange`.
A song with 16 voices needs one channel more than exists, so the allocator reuses the oldest idle channel and emits a new `ProgramChange`.
Each melodic and drum note emits `NoteOn` at its slice tick and `NoteOff` at `start + duration`.
An overlapping onset on the same `(channel, key)` closes the earlier note first.

## Model Specification

### Shared Event Embedding (`EventEmbed`)

Each event maps to `d_inner` (default `256`):

- `Melodic`: `E_kind(1) + key(v) + E_pc(p % 12) + E_oct(p / 12) + E_pitch(p) + E_dur(d)`, with the voice key `key(v) = E_voice(v) + E_instr(roster[v]) + E_group(group(roster[v]))`.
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

The roster step uses the same encoder blocks over `1 + 16` slots: `cls + roster_token + E_delta(0) + context(t = 0)`, then the 16 voice keys, with inactive voices masked. Its output `r` replaces the slice vector at step 0.

### Temporal Mamba-3 Stack

`burn-mamba` `Layers<Mamba3>` processes `[Start latents | r, s_0, ..., s_{M-2}]` with right-padding mask `pad_bm`.
The last start latent predicts the roster (seedless start). The roster vector `r` predicts slice `0`.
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
     - `voice`: `16`-way pointer softmax with logit `W_q(u) · key(v) / sqrt(d_inner)` for each voice `v`. Inactive voices get logit `-1e4` in training and `-inf` in generation.
     - `pitch | voice`: `u_p = norm(u + W_cv(key(v)))`, then `128`-way softmax from `W_pitch(u_p) + broadcast_pc(W_pc(u_p)) + broadcast_oct(W_oct(u_p))`.
     - `dur | voice, pitch`: `u_d = norm(u_p + W_cp(E_pc + E_oct + E_pitch))`, then `40`-way softmax from `W_dur(u_d)`.
   - `Drum`:
     - `drum_key`: `65`-way softmax from `W_drum(u)`. A drum hit has no duration.
   - `Tempo`: `48`-way softmax from `W_tempo(u)`.
   - `DrumKit`: `7`-way softmax from `W_kit(u)`.

### Causal Roster Decoder

From the temporal context `h_r` before the roster step (the last start latent):

1. `ctx_r = proj_h(h_r) + roster_token`.
2. Build the sequence `[ctx_r, key(0), ..., key(14)]` (length 16) plus learned roster positional embeddings.
3. Run the slice decoder blocks (shared weights), then `RmsNorm`.
4. `roster`: `115`-way softmax at position `j` from `W_roster(u_j)`: the instrument of voice `j`, or `End` (class `114`). The positions of the active voices and the one `End` position after them are supervised. A 16-voice roster has no `End` position.

Generation decodes the roster autoregressively until `End` or 16 voices. Position `0` masks `End`, so a generated roster declares at least one voice (the corpus minimum is `4`). A seeded render pins the roster of the seed song instead.

## Loss and Calibration

The loss is the exact unweighted negative log-likelihood normalized by valid decoder slots and roster positions:

- `loss = (sum_valid_slices NLL(delta) + sum_valid_slots NLL(slot) + sum_roster_positions NLL(roster)) / (num_valid_slots + num_roster_positions)`.

The roster step supervises no delta and no slice slot.

Each head computes `log_softmax` in `f32`.
No class reweighting (`pos_weight = 1`) distorts the learned distribution.
Metrics log per-head NLL, per-head argmax accuracy, NLL per slice, and NLL per note on plain (`inner()`) tensors in one `Transaction`.

## Training Pipeline

- Parse all corpus `.mid` files once at startup into `Vec<SliceSong>` in memory (~500 songs take a few megabytes).
- Each epoch shuffles songs and groups similar-length songs into mini-batches (`batch_size`, default `2`). Each batch right-pads to its longest song.
- Songs up to `max_window_slices` steps (default `512`, the roster step included) train in a single full-song forward and backward pass with `Balanced` gradient checkpointing.
- Longer songs split into overlapping consecutive step windows (stride `window - 1`). Windows carry `Mamba3Cache` through `cache_detach`. Start latents and the roster step occur only on window 0, and every window carries the roster of each row for the voice head.
- No held-out split and no curriculum window cap.
- Periodic checkpoints save burnpack weights, optimizer state, and both seedless free-run and teacher-forced `.mid` renders (sampled and greedy).

## Checks

1. **MIDI round-trip**: parse synthetic and multi-tempo MIDI to `SliceSong` and export back to `.mid`. Check timing, tempo changes, drums, overflow splitting, the roster, first-onset voice numbering, and the 16-voice channel share.
2. **Forward-step parity**: tiny `SliceAr` `forward_temporal` matches `prime` + roster step + `step` slice by slice across chunk boundaries. Sequential slot and roster decoding match parallel teacher-forced decoding.
3. **Batch independence**: right-padded batch outputs match single-song outputs for every row, in the temporal stack, the voice head and the roster head.
4. **Autodiff and finite guards**: one training step produces finite loss and gradients on encoder, Mamba-3, decoder, and roster parameters. Inference on `model.valid()` stays off autodiff.
5. **End-to-end generation**: `rollout_song` and `write_song_mid` write valid `.mid` files under both `Sampled` and `Greedy` decode modes. Free runs stay inside the roster, and seeded runs keep the pinned roster.
