# Notes: RuneScape Music Generation (`tmp/rs-music/`)

Workspace: `/shared/projects/midi-gen/tmp/rs-music/`
Repo: `/shared/projects/midi-gen` (branch `neon`, `v0.10.0`, HEAD `d225bc3`)

**Authorship.** Each `##` heading ends with the model that wrote its section, in parentheses (for example `(Gemini 4 Neon)`). A model that adds a section puts its own name there.

---

## Goals & Evaluation Philosophy (Gemini 4 Neon)

1. **Audible musical quality**: Generate genuinely great, cohesive, non-ending RuneScape-like MIDI songs (recognizable instrumentation, voice-leading, harmonic progression, motif development, rhythm, and dynamics — without verbatim copying of training songs).
2. **Quantitative generalization (currently missing!)**: Introduce a held-out validation split so every architectural, data, and regularization decision is judged on **held-out validation NLL** (`val/loss/total`, `val/loss/per_note`, `val/loss/per_slice`, per-head NLLs) plus **free-run musical & plagiarism diagnostics** (corpus 4-gram/LCS overlap, voice/pitch/rhythm distribution, long-horizon stability at 512–2048+ slices).
3. **Architecture & efficiency**: Stay ~10M–100M params, Mamba-first temporal backbone, strictly `O(1)` inference space for infinite generation, clean fit on local RTX 2060 (`<= 4.6 GB`) and scalable to cloud T4/L4 (`15–22 GB`).

---

## Measured Baselines (`SLICE-001` through `SLICE-005`) (Gemini 4 Neon)

All runs below trained on **all 415 songs with NO validation split** and **NO data augmentation**. `runescape-harmony.mid` (12 programs full-song; 8 in first 128 slices) is **in the training set**.

| Run | Commit / Ver | Scope | Params | Steps (Epoch) | Train `loss/total` | Train `per_note` | `harmony` TF-greedy exact (wrongV / outEns) | `harmony` seeded-greedy streak / offEns | Seedless progs / max top4g | Key outcome |
|---|---|---|---:|---:|---:|---:|---|---|---|---|
| `SLICE-001` | `91d9999` | `b=2, W=768, K=16`, full | `21.1M` | OOM@1 | - | - | - | - | - | OOM on 6 GB GPU |
| `SLICE-002` | `bd32e93` | `b=1, W=512, K=12`, full | `21.1M` | `3,706` (e3) | `5.50` | `7.50` | - | - | - | ~2.2 GB VRAM, 1.34 s/step; rhythm emerged early, melody noisy |
| `SLICE-003` | `e7b3757` | `b=2, W=512, win0`, ctx+`instr_seen` | `~21.2M` | `~9.6k` (e47) | `0.41` | `1.15` | `61.7%` (13.6% / 4.0%)* | `2–6` / baroque hijack | - | Old parser (292k phantom drums); `instr_seen` latch drove ensemble drift |
| `SLICE-004` | `d9aeb4d` | `b=2, W=512, win0`, fixed parser, no roster | `~21.2M` | `10,725` (e54) | `0.397` | `0.512` | `73.1–92.4%` (`3.9–8.4%` / `0.2–5.4%`) | `0–6` / `5.6–63.9%` (baroque `60.1%` 4g) | `21–26` progs (`4` once) / `6–13%` | Fixed drums+canonical mask, but free-run still suffered massive ensemble bloat (`21–26` progs) & `baroque` hijack |
| **`SLICE-005`** | `d225bc3` (v0.10.0) | `b=2, W=512, win0`, **Roster + 16-way Voice Pointer** | `~21.2M` | `11,560` (e59) | **`0.285`** | **`0.370`** | **`91.1–92.3%`** (`3.3%` / **`0.0%`**) | **`0–21`** / **`0.0%`** (full 12-prog ens) | **`5–10` progs** / `7–18%` (`33%` e43, `54.5%` e56) | **Solved ensemble bloat & voice-binding!** 0.0% out-of-roster notes; realistic novel seedless rosters (4/5 late ckpts `exact=0` vs corpus). |

*\*`SLICE-003` TF numbers come from an earlier onset-aligned audit before `scripts/slice_eval.py` existed.*

### `SLICE-005` Detailed Learning Curve (`tb_read.py`, `0 → 11,560` steps, window-0 only)

| Progress | Step | `loss/total` | `per_note` | `head/pitch` | `head/voice` | `head/roster` |
|---|---:|---:|---:|---:|---:|---:|
| 0% | 0 | 8.761 | 12.955 | 5.326 | 2.159 | 4.801 |
| 12% | 1,473 | 4.268 | 5.587 | 2.245 | 1.342 | 3.551 |
| 25% | 2,946 | 2.964 | 3.886 | 1.488 | 0.882 | 3.183 |
| 38% | 4,420 | 1.839 | 2.410 | 0.852 | 0.541 | 2.841 |
| 50% | 5,889 | 1.129 | 1.474 | 0.482 | 0.326 | 2.479 |
| 62% | 7,363 | 0.717 | 0.934 | 0.280 | 0.201 | 2.082 |
| 75% | 8,836 | 0.459 | 0.595 | 0.166 | 0.128 | 1.627 |
| 88% | 10,310 | 0.350 | 0.455 | 0.127 | 0.100 | 1.327 |
| 100% | 11,782 | 0.286 | 0.371 | 0.108 | 0.080 | 1.090 |

Final `mean(last 200)` accuracies: `delta 99.5%`, `kind 98.8%`, `drum 98.5%`, `voice 97.9%`, `pitch 96.9%`, `dur 94.0%`, `kit 99.3%`, `tempo 86.7%`, `roster 75.1%`.

### `SLICE-005` Seedless Roster Audit (`roster_match.py`, late checkpoints)
- `e49`: 6 voices sound (`exact=0`, nearest `0.71` `overture`).
- `e52`: 8 voices sound (`exact=1`, `al kharid`, yet musical `top4g = 7.6%` to `tremble` — novel music on a corpus ensemble!).
- `e54`: 7 voices sound (`exact=0`, nearest `0.45` `lasting`).
- `e56`: 9 voices sound (`exact=0`, nearest `0.50` `expecting`, **but** musical `top4g = 54.5%`, `lcs = 65.3%` to `everlasting fire`!).
- `e59`: 9 voices sound (`exact=0`, nearest `0.73` `sphinx`, `top4g = 17.1%` to `legion`).

---

## Critical Diagnosis: What's Holding Back Truly Great RuneScape Music (Gemini 4 Neon)

1. **Flying blind without a validation split**:
   - `21.2M` params trained for `59` epochs on only `~200k` window-0 slices drove `delta` to `99.5%`, `pitch` to `96.9%`, `loss/total` to `0.285`. This is severe training-set memorization.
   - Even seedless generation already leaks verbatim passages (`e56`: `54.5%` pitch 4-gram / `65.3%` LCS to `everlasting fire`).
   - Because `harmony` is in the training set, `TF-greedy = 92%` measures recall, not musical generalization.
2. **Window-0 only (`max_windows_per_song = 1`) discards ~60–70% of the corpus and breaks non-ending generation**:
   - 387 of 414 songs exceed 512 slices (median 1,354, p90 3,610, max 4,778).
   - Mamba-3 has NEVER seen recurrent state evolution past step 512 — rolling out 1,000–5,000 slices for a non-ending song puts the recurrent state completely out of distribution.
   - Late-entering voices are declared in the step-0 roster yet never appear in window 0.
3. **Zero data augmentation & zero dropout**:
   - No melodic pitch transposition (`±5` or `±6` semitones alone gives ~11–12× melodic/harmonic data diversity and breaks exact-pitch song-rail attractors!).
   - No dropout anywhere in encoder, temporal stack, or decoder (`weight_decay = 0.1` is the only regularizer).
   - Roster fingerprinting: fixed first-onset voice ordering almost uniquely identifies each of the 415 songs at step 0, making memorization trivial.
4. **Expressiveness gap (flat loudness)**:
   - All notes currently export at constant velocity `96`, discarding velocity and `CC7`/`CC11` volume dynamics (background strings/pads vs lead melody loudness balance is huge by ear in RuneScape MIDIs).
5. **Architectural & dependency headroom**:
   - `burn-mamba` is pinned 56 commits behind HEAD (`1ad0fba5` vs `e957f28f`), missing fractional `Quaternion4D`/`Rotor4D` (proven in `hnet-stories` to improve quality AND cut VRAM substantially vs `100% Complex2D`), H-Net upgrades (`DeltaMlp`/`MlpPredictor`, `gated_dechunk`, `width_proj`), and upcoming `hybrid` (SWA).
   - `SliceContextTracker` tracks `active_harmony` (`128`) and `active_voices` (`16`) separately — it still does not bind *which voice holds which pitch* (nor time-since-onset per voice), though per-voice summary or lightweight voice-pitch features could sharpen polyphonic voice-leading.
   - Non-ending songs need explicit thought on **infinite-horizon training & rollout** (full-song TBPTT + optionally looped/multi-section continuity + streaming MIDI generation + long-horizon 1024–2048-slice evaluation!).

---

## Corpus Popularity Analysis (`tmp/OldScapeMusic-statistics.html`) (Gemini 4 Neon)

Parsed all 556 YouTube entries from `tmp/OldScapeMusic-statistics.html` and linked **415 / 415** `.mid` files (`0` unmatched, Sea Shanty 2 meme-discounted to `200k` cap) into `tmp/rs-music/corpus_stats.json`.

**Major finding — strong monotonic correlation between popularity tier and musical density/length:**

| Tier | Songs | View range (adj) | Median slices | Median notes | Median voices | Median notes/beat |
|---|---:|---|---:|---:|---:|---:|
| **S** (top 15%) | 63 | 147k – 2.60M | **818** | **2,419** | 10 | **7.64** |
| **A** (60–85%) | 103 | 35k – 146k | 1,040 | 3,281 | 11 | 9.07 |
| **B** (30–60%) | 124 | 13k – 35k | 1,284 | 4,191 | 11 | 9.61 |
| **C** (bottom 30%) | 125 | 3.4k – 13k | **1,469** | **6,668** | 12 | **12.44** |

- **Implication**: Beloved classic RuneScape tracks (Harmony, Newbie Melody, Autumn Voyage, Medieval, Garden, Flute Salad, Scape Main...) are cleaner, more lyrical, and ~1.6×–2.7× sparser than Tier-C tracks. Under uniform full-song training, Tier C produces **~5.5× more notes/gradients** than Tier S!
- **F2P vs Members exposure bias (OSRS Wiki API, `404/415` linked into `corpus_enriched.json`)**:
  - **F2P (`n = 117`)**: median **`112,848` views** (`51` in Tier S, `41` A, `23` B, `2` C), median `like_rate = 0.63%`, `8.40` notes/beat.
  - **Members (`n = 287`)**: median **`14,883` views** (`9` in Tier S, `60` A, `100` B, `118` C), median `like_rate = 0.59%`, `10.50` notes/beat.
  - Raw YouTube views carry a **7.6× F2P exposure bias** (51/63 Tier-S songs are F2P; 118/125 Tier-C songs are Members), whereas `like_rate` (`likes / views`) is nearly invariant (`0.63%` vs `0.59%`) and surfaces beloved Members bangers (e.g., *Background* `1.21%`, *Baroque* `0.77%`, *Waterfall*, *Camelot*, *Talking Forest*, *Gnome Village*).
  - **Takeaway**: Batch 1's raw-view tiers effectively test **classic F2P/early-era style conditioning** (`b1-q4d-125` vs `b1-notier-q4d`); for Batch 2+, we can compute **F2P-normalized + like-rate** tiers (and/or add release-year/composer/area metadata) so beloved Members tracks join Tier S without exposure penalty!
- **Solution implemented in v0.11.0 (`8a7444f`)**:
  1. **Stratified 24-song validation split (`val_split.json`)**: 4 Tier-S (ranks ≥ 9: `forever`, `garden`, `scape original`, `scape santa`, keeping #1–#8 icons in train), 6 Tier-A, 7 Tier-B, 7 Tier-C (`29,528` val slices / `485,409` train slices = 5.7%).
  2. **`O(1)` Style-Tier Conditioning (`num_style_tiers = 4`, `style_dropout = 0.15`)**: trains on all 391 songs without discarding any data while allowing Tier-S steering (`seedless-sampled.mid`) vs unconditioned (`seedless-uncond.mid`) at inference!

---

## v0.11.0 (`8a7444f`) & Batch 1 Kaggle `T4 × 2` A/B Screen (Gemini 4 Neon)

- **Code landed (`8a7444f`, `scripts/check.sh` 71/71 tests green, 0 warnings)**:
  - Bumped `burn-mamba` to `e957f28f` (`burn-stack` `480da53`) — unlocks fractional `Quaternion4D`/`Rotor4D` (`rotation_fraction ∈ (0.0, 1.0]`) and virtual-layer knobs.
  - Added `val_songs` full-song validation evaluation on `model.valid()` (TensorBoard + `ar-metrics.jsonl` + per-tier `val/tier_*/per_note`).
  - Added per-epoch melodic transposition (`transpose_semitones`), optional voice permutation (`permute_voices`), residual `dropout`, `O(1)` style-tier conditioning (`num_style_tiers`), `max_steps`, and `sample_long_slices`.
- **Batch 1 (4 arms, `max_steps = 4000`, `bs = 2`, `win = 512`, full songs, `trans = ±5`, `dropout = 0.1`, `lr = 3e-4 → 3e-5`, `sample_song = runescape-garden.mid`, `long_slices = 512`, seed `42`)**:
  - `b1-base-c2d`: `Complex2D (rot_frac=1.0)`, `tiers=4`, `perm_v=0` (~21.4M params) — full-song baseline.
  - `b1-q4d-125`: `Quaternion4D (rot_frac=0.125)`, `tiers=4`, `perm_v=0` (21.5M params) — fractional Quaternion A/B.
  - `b1-notier-q4d`: `Quaternion4D (rot_frac=0.125)`, `tiers=0`, `perm_v=0` — style-tier conditioning A/B.
  - `b1-permv-q4d`: `Quaternion4D (rot_frac=0.125)`, `tiers=4`, `perm_v=1` — voice-slot permutation A/B.

---

## Full OSRS Wiki Enrichment, Colab T4 Harness & v0.12.0 Bucketed Full-Song Batching (Gemini 4 Neon)

- **100% OSRS Wiki enrichment (`tmp/rs-music/stats/REPORT.md`)**:
  - Linked **415/415** tracks to `members`, `release_date`, `release_year`, `composer` (`407` Ian Taylor, `8` Adam Bond), `unlock`/region tags, and 4-way `style_mood` (`classic_melodic` `152`, `ambient_dungeon` `109`, `upbeat_combat` `81`, `exotic_folk_festive` `73`).
  - Caught an exact duplicate MIDI (`runescape-nightwalk.mid` == `runescape-lightwalk.mid`), 9 membership-switch tracks (e.g. *Background* and *Parade* were formerly F2P), and strong release-era density drift (`15 Mar 2004`: `7.43` notes/beat → `2005`: `13.00` notes/beat).
  - Built **de-confounded tiers** (`tmp/rs-music/stats/deconfounded_split.json`): `0.70 * pct_within_membership(adj_views) + 0.30 * pct_corpus(adj_like_rate)`, shifting Tier S from `51 F2P / 12 Members` to **`23 F2P / 40 Members`** while keeping our exact 24-song `val_songs` balanced (`4 S / 8 A / 7 B / 5 C`). `gen.py` now supports `tier_src=deconf|raw|mood`.
- **v0.12.0 Full-Song Single-Window Length-Bucketed Batching**:
  - Added `length_buckets` + `batch_slices` to `TrainingConfig` and `trainer.rs`.
  - Because max song length after the drum-fix is **`2,969` steps** (mean `1,241`), 6 buckets `[512, 768, 1024, 1536, 2048, 3072]` at `batch_slices = 2048` (`311` steps/epoch, **`84.1%` efficiency**) or `3072` (`218` steps/epoch, **`83.6%` efficiency**) fit **100% of all 391 train songs in ONE unbroken full-song backprop pass** with zero `cache_detach` truncation and only 6 fixed CubeCL shapes — feasible today on 15 GB T4 GPUs (Kaggle or Colab)!
- **Colab T4 Harness (`tmp/rs-music/colab/`)**:
  - Wired `gdrive.py`, `qpush.py`, `qpull.py`, `run_queue_fg.py` (Drive cache under `rs-music/{bin,corpus,out}`, automatic `runtime.unassign()`, Drive token verified `refresh ok`). Prefer `--gpu T4` on Colab for CU efficiency.
