# Handoff & Roadmap: RuneScape Music Generation (`tmp/rs-music/`)

Read [ORIENTATION.md](ORIENTATION.md) (constraints, tools, compute) and [notes.md](notes.md) (baselines, popularity analysis, Batch 1 setup) first.

---

## 1. Current State (`v0.11.0`, commit `8a7444f`, `scripts/check.sh` 71/71 green)

- **Popularity stats linked (`415/415`, 0 unmatched)**:
  - `tmp/rs-music/corpus_stats.json` (Sea Shanty 2 meme-discounted to `200k` cap).
  - Discovery: Tier S (top 15%, iconic classics) is ~1.8× shorter and ~1.6× sparser (`7.64` notes/beat, med `2,419` notes) than Tier C (`12.44` notes/beat, med `6,668` notes). Uniform full-song training gives Tier C ~5.5× more notes than Tier S!
- **Stratified 24-song held-out validation split (`tmp/rs-music/val_split.json`)**:
  - `391` train (`485,409` slices) / `24` val (`29,528` slices, `5.7%`): 4 Tier-S (ranks ≥ 9: `forever`, `garden`, `scape original`, `scape santa`, keeping #1–#8 icons in train), 6 Tier-A, 7 Tier-B, 7 Tier-C.
  - Default held-out sample song: `runescape-garden.mid`.
- **v0.11.0 shipped**:
  - Bumped `burn-mamba` to `e957f28f` (`burn-stack` `480da53`) — unlocks fractional `Quaternion4D`/`Rotor4D` and virtual-layer knobs.
  - Full-song validation eval on `model.valid()` → TensorBoard (`val/*`) + `ar-metrics.jsonl` (including per-tier `val/tier_0..3/per_note`).
  - Per-epoch melodic transposition (`±5`), optional voice-slot permutation, residual dropout, `O(1)` style-tier conditioning (`num_style_tiers = 4`, `style_dropout = 0.15`), `max_steps`, and `sample_long_slices = 512`.
- **Kaggle `T4 × 2` harness live (`tmp/rs-music/kaggle/`)**:
  - Corpus dataset `swfsql/rs-midi-corpus` (`3.4 MB`) ready.
  - CUDA binary built & stripped (`tmp/rs-music/bin/midi-gen`, `41 MB` gzipped).
  - **Batch 1 pushed to `swfsql/rs-music-runner`** (4 arms, `max_steps = 4000`, `bs = 2`, `win = 512`, full songs, `trans = ±5`, `dropout = 0.1`, `lr = 3e-4 → 3e-5`, seed `42`):
    1. `b1-base-c2d`: `Complex2D (1.0)`, `tiers=4`, `perm_v=0`
    2. `b1-q4d-125`: `Quaternion4D (0.125)`, `tiers=4`, `perm_v=0`
    3. `b1-notier-q4d`: `Quaternion4D (0.125)`, `tiers=0`, `perm_v=0`
    4. `b1-permv-q4d`: `Quaternion4D (0.125)`, `tiers=4`, `perm_v=1`

---

## 2. How to Check & Pull Batch 1

```bash
tmp/rs-music/kaggle/kg.sh kernels status swfsql/rs-music-runner
tmp/rs-music/kaggle/kpull.sh          # pulls finished runs into tmp/rs-music/runs/ and runs summ.py
python3 tmp/rs-music/summ.py          # compares val_per_note, Tier-S val, per-head NLLs
```

Inspect renders by ear from `tmp/rs-music/runs/<arm>/ar-sample-*/`:
- `seedless-sampled.mid` (Tier S steered) vs `seedless-uncond.mid` (unconditioned)
- `seedless-long.mid` (512 slices, multi-minute continuity check)
- `seeded-sampled.mid` / `seeded-greedy.mid` / `teacher-forced-greedy.mid` on **held-out** `runescape-garden.mid`

---

## 3. Next Decisions & Batch 2 Plan (After Batch 1 Lands)

1. **Read Batch 1 winners** on `val_per_note`, `val/tier_0` (Tier S), speed/VRAM, plagiarism (`slice_eval.py`), and ear test:
   - Did fractional `Quaternion4D (0.125)` beat `Complex2D (1.0)` on val & speed/VRAM?
   - Did `tiers=4` beat `tiers=0` on `val/tier_0` and sound clearly more "classic RuneScape" on `seedless-sampled.mid` vs `seedless-uncond.mid`?
   - Did `perm_v=1` improve held-out val and reduce corpus 4-gram copying?
2. **Next high-leverage code upgrades (`v0.12.0`)**:
   - **Effective loudness / velocity dynamics** (`vel * CC7 * CC11` quantized to 8–16 bins) — biggest audible leap for ear quality (lead melody vs soft pads/strings!).
   - **Per-voice pitch/onset context** (binding *which voice* holds/last-played *which pitch*, `O(1)` space) — closes the remaining voice-pitch binding gap in `SliceContextTracker`.
   - **Infinite/looped continuation training** (optional wrap-around windowing across song loop boundaries so non-ending 2,000–10,000-slice rollouts stay musically cohesive forever!).
   - **Scaling & shape sweep (Batch 2 on Kaggle/Colab)**: `d_model` / `n_layer` / `mimo_rank` (`1` vs `2` vs `4`) / `rot_frac` (`0.0625` vs `0.125` vs `0.25`) / `dropout` (`0.1` vs `0.15` vs `0.2`) / `lr` / `bs=4`, plus **1-stage `End`-mode H-Net** or **`hybrid` SWA** once ready.
3. **Optional local run (for user on RTX 2060)**:
   - User can launch the Batch-1 winning config (or a long `20k`-step run of it) locally anytime via `tmp/rs-music/run_one.sh` or `./run.sh`, since every Batch-1 config uses `bs=2, win=512` (`<= 4.6 GB` VRAM).
