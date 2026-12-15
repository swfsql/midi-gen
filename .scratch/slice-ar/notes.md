# SliceAr Experiment Notes

Measured runs and open experiment ideas on branch `neon`.
Architecture and data details live in [spec.md](spec.md).
The design handoff after `SLICE-003` is [slice-003-handoff.md](slice-003-handoff.md). The census below predates commit `fb1ef38`.

## Corpus Census (`--stage sanity`)

Run on the 415-song RuneScape corpus (`ppq = 24`):

- At `max_events_per_slice = 16`: `725,444` slices, `2,155,027` events, `2,154,148` notes, mean `2.97` events/slice, `1,443` wait slices (`0.20%`), `1,138` overflow slices (`0.16%`).
- At `max_events_per_slice = 12`: `733,049` slices (`+1.0%`), `8,743` overflow slices (`1.19%`).
- Slices per song (`k = 12`): min `118`, p50 `1,354`, p90 `3,610`, p95 `3,948`, max `4,778`, mean `1,766.4`.
- Events per slice (`k = 12`): p50 `2`, p90 `7`, p95 `9`, p99 `12`, max `12`, mean `2.94`.
- Sample song `runescape-harmony.mid`: `768` slices, `3,231` notes.

## Measured Runs

### `<artifacts>/SLICE-001` (commit `91d9999`)

- Config: `batch_size = 2`, `max_window_slices = 768`, `max_events_per_slice = 16`, variable window length, `active_harmony` in encoder only, `21.1M` params.
- Step 0 initialized cleanly (`loss/total = 12.64`, all 9 heads near `ln(C)`).
- Step 1 OOM allocating a `377.0 MiB` (`395,313,152` bytes) cubecl pool slab right after 6 GPU checkpoint renders.
- Root causes: `2 * 768 = 1,536` slices/step, `k = 16` padding ~81% of slots, duplicate `EventEmbed`, variable sequence shapes fragmenting cubecl slabs, and missing post-checkpoint `memory_cleanup()`.

### `<artifacts>/SLICE-002` (commit `bd32e93`)

- Config: `batch_size = 1`, `max_window_slices = 512` (fixed padded window), `max_events_per_slice = 12`, deduplicated `EventEmbed`, `lr = 2e-4 -> 2e-5` over `200k` steps, full songs (`max_windows_per_song = None`), `21,144,496` params.
- Hardware: `midi-gen` VRAM ~`2,172 MiB` (~`1,600 MiB` after cleanup, ~`2.8 GB` total with host desktop), `74%` GPU util, ~`1.34 s/step`, ~`1,612` steps/epoch (~`36 min/epoch`).
- Progress (`mean(last 200)` across 3,706 steps, ~`2.3` epochs, stopped cleanly at `e3-it3588`):
  - `loss/total`: `13.10` (it 0) -> `6.78` (it 899) -> `6.05` (it 1,872) -> `5.50` (it 3,706).
  - `loss/song/per_note`: `17.12` -> `9.25` -> `8.18` -> `7.50`.
  - `acc/head`: `delta` `68.9%` (`loss 1.07`), `kind` `75.8%`, `instr` `45.7%` (`loss 2.36`), `dur` `33.1%`, `pitch` `24.5%` (`loss 2.91`), `drum` `32.5%`, `drum_dur` `29.5%`, `kit` `95.0%`.
- Renders at `e3-it3588`: sampled note counts (`288` seedless, `367` seeded, `663` TF vs `565` ground truth) and pacing are calibrated. Dominant voices consolidate (`[46]` Harp, `[45]` Pizzicato, `[49]` Slow Strings), while early-epoch instrument scatter stays visible. By ear, rhythm emerges first while melody is still noisy.

### `<artifacts>/SLICE-003` (commit `e7b3757`, running as fast baseline)

- Config: adds `SliceContextTracker` (`128` active harmony + `228` active/seen melodic instruments + `16` beat phase at periods `12..384` ticks) into both encoder `CLS` and decoder `ctx_m`. Sets `batch_size = 2` (uniform batch filling), `max_window_slices = 512`, `max_windows_per_song = Some(1)` (window-0 fast baseline), `lr = 3e-4 -> 3e-5` over `100k` steps.
- Hardware: `midi-gen` VRAM peaks at `4,776 MiB` (`3,706 MiB` trough), `98%` GPU util, ~`2.50 s/step`, `208` steps/epoch (~`8.6 min/epoch`).
- Watch item: `4,776 MiB` sits just above the `4.6 GB` target. If it shows VRAM instability, drop `"max_window_slices"` to `384` in `ar-training_config.json` (no weight shape change, ~`25%` less activation VRAM, ~`6.5 min/epoch`).

### `<artifacts>/SLICE-004` (commit `d9aeb4d`, post-fix baseline)

- Config: the `SLICE-003` scope (`max_windows_per_song = 1`, window `512`, `batch_size = 2`, same LR schedule) on the three post-`SLICE-003` commits (phantom drum fix, no drum duration, canonical decode mask). No Direction A.
- Learning curve matches `SLICE-003` step for step on the harder data (`loss/song/per_note` `1.107` vs `1.149` at step 6.9k).
- `scripts/slice_eval.py`, `harmony`, `teacher-forced-greedy` exact `(program, pitch)`: `73.1–92.4%` from `e37` to `e54`, with in-ensemble wrong-voice `3.9–8.4%`.
- Free run: seedless renders use `15–30` programs in `40–75` beats (corpus p50 `5–7`, max `12–13`). `seeded-greedy` puts `13–56%` of post-seed notes outside the `harmony` ensemble, and it copies `runescape-baroque.mid` between `e37` and `e43`. The `instr_seen` latch keeps every stray instrument draw in the context.

### `SLICE-005` (v0.10.0, first Direction A run)

- Each song opens with a roster step that declares up to 16 `(channel, instrument)` voices. A 16-way voice pointer head replaces the 114-way instrument head, masked to the roster. The context drops `instr_seen` and the 228-float instrument block for 16 active-voice flags (`SLICE_CONTEXT_DIM = 160`). No extra attention tokens.
- Scope: same as `SLICE-004`. Needs a fresh run directory (persisted config and record layout changed).
- Target at ~7k–9k steps: `teacher-forced-greedy` exact on `harmony` `>= 75%` by ~7k and `>= 80%` by ~9k, seedless rosters near the corpus (p90 `8` programs sound in the first 40 beats), and no off-ensemble cascade in `seeded-greedy`.

## Open Ideas and Next Steps

1. **Evaluate `SLICE-003` over epochs 10–50**: track `loss/head/instr`, `loss/head/pitch`, `loss/song/per_note`, and listen to `seeded-sampled.mid` / `seedless-sampled.mid` vs `SLICE-002`.
2. **VRAM safety knob**: lower `max_window_slices` to `384` if `SLICE-003` nears OOM at `4,776 MiB`, or test `--features "backend-cuda,fusion"` for speed vs VRAM.
3. **Causal context A/B ablations**: toggle `active_harmony`, `active_instruments`, and `beat_phase` independently on the fast window-0 baseline once `SLICE-003` converges.
4. **Full-song continuation**: set `max_windows_per_song = None` (or resume `SLICE-003` weights with `null` in `ar-training_config.json`) to train beyond the first 512 slices.
5. **Per-voice / per-instrument Mamba-3 state (axial architecture)**: fold active voices (`V <= 8` per song) into batch for a narrow per-voice Mamba-3 (`d_voice = 64–96`). Interleave cross-voice self-attention every 2–3 layers so each voice keeps its own cache without 16x VRAM cost.
6. **Channel-separated voices**: keep separate MIDI channels with the same instrument distinct (deferred from v0.8.0).
7. **Data augmentation and expressiveness**: pitch transposition augmentation (once overfitting appears on the 415 songs) and quantized note velocities.
8. **Piano-roll / H-Net alternative**: compare against a non-lookahead piano-roll representation or causal H-Net dynamic patchfication once the upstream H-Net update lands.
9. **Script upkeep**: update `scripts/midi_stat.py` (`1-musical-step` threshold assumes 192 ticks) and `scripts/README.md` for `SliceAr` render filenames and TensorBoard tags.
