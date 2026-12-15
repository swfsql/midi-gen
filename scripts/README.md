# scripts/

Read-only analysis tools for a training run and its corpus.
The scripts use Python 3 with no third-party packages by default.
The training host lacks `mido`, `tensorboard`, and `protobuf`.
Each script includes its own format parser.
No script writes to an artifacts directory or modifies the model.

Two scripts require extra packages from **`requirements.txt`**
(`pip install -r scripts/requirements.txt`).
The host clears installed packages on reset, so reinstall them when needed.
`lane_diag.py` requires **numpy** to reduce full logit tensors instead of a few scalars.
`instrument_changes.py` requires **mido** to reproduce the MIDI parse across all 415 corpus files.

Each script's module docstring holds its full documentation (`--help`, or the top of the file).
This file is the index.

| script | reads | reach for it when |
|---|---|---|
| `slice_eval.py` | `ar-sample-e*` renders, `ground-truth.mid`, optional corpus | Scoring each `SliceAr` checkpoint: teacher-forced voice errors, seeded off-ensemble share and copy matches, seedless ensemble size |
| `midi_stat.py` | `*.mid` renders | Inspecting audible output (metrics decode by argmax, while a free run samples) |
| `tb_read.py` | `ar-tensorboard/` | Reading a series value or trend without TensorBoard |
| `bpk_read.py` | `ar-model.bpk` | Inspecting learned scalar parameters that loss curves hide |
| `lane_diag.py` ⚠ | `lane-diag/` + `lane-diag-free/` dumps (`--lane-diag`) | Testing lane identity with **numpy** (`BACKLOG.md` open item 1) |
| `instrument_changes.py` ⚠ | the corpus `.mid` files | Counting mid-song channel instrument changes with **mido** |

```bash
ART=<artifacts>/<name>--NNN
CORPUS=<corpus>

# Score every SliceAr checkpoint of a run (~15 s with the corpus columns).
scripts/slice_eval.py "$ART" --corpus "$CORPUS" --song "$CORPUS/runescape-harmony.mid"
scripts/slice_eval.py "$ART" --last 4

# Score renders against the ground truth. `spurious` counts onsets on channels that are muted in
# the reference span. On a teacher-forced render those cannot be drift, so they measure the
# per-tick distribution's false positives. `voiced` counts onsets on channels that sound.
# Falling spurious with steady voiced indicates a threshold problem.
# Both falling indicates a knowledge problem.
scripts/midi_stat.py --against "$ART/quantized-song-0-0.mid" "$ART/ar-sample-e*/teacher-forced-0-0.mid"

# Each sample dir holds BOTH decodes of each render: the plain name is sampled, and `-argmax`
# is the deterministic decode that the frontier metrics score. Comparing the pair at one checkpoint
# measures calibration: same model, same span, same ground truth, so the difference is the
# distribution's spread around its argmax.
scripts/midi_stat.py --against "$ART/quantized-song-0-0.mid" \
  "$ART/ar-sample-e10595-it14006/teacher-forced-0-0.mid" \
  "$ART/ar-sample-e10595-it14006/teacher-forced-argmax-0-0.mid"

# Per-channel dump of one file (onsets, median duration, 1-musical-step share, programs).
scripts/midi_stat.py "$ART/ar-sample-e10595-it14006/generation-0-0.mid"

# Every logged series, or a filtered set. `gate/specificity` also prints the expected count of
# sampled false note-ons per grid tick.
scripts/tb_read.py "$ART/ar-tensorboard"
scripts/tb_read.py "$ART/ar-tensorboard" note_on/gate joint/changed
scripts/tb_read.py "$ART/ar-tensorboard" --trend note_on/gate/specificity

# Learned scalars. Named tensors of <= 32 elements are printed outright.
scripts/bpk_read.py "$ART/ar-model.bpk" rim_copy_scale veto_proj.bias _tied.scale
scripts/bpk_read.py "$ART/ar-model.bpk" --names

# Lane identity (open item 1). One run writes both halves (teacher-forced per-tick distribution
# and free-run trajectory) without training. Only the free half emits `.mid`:
#   cargo run --release --features "backend-cuda,fusion" -- --lane-diag --artifacts-path "$ART" --corpus "$CORPUS"
# Then run analysis on either dump:
scripts/lane_diag.py "$ART/lane-diag" --model "$ART/ar-model.bpk"   # Propensity: check whether lanes leak.
scripts/lane_diag.py "$ART/lane-diag-free"                          # Consequence: check whether leaks stick.

# Corpus check, no run needed (~90 s over 415 files). `$CORPUS` is the directory that a run
# reads with `--corpus`. The full set lives in its `bak/` directory.
scripts/instrument_changes.py --dir "$CORPUS/bak"
scripts/instrument_changes.py --dir "$CORPUS/bak" --verbose   # per-song listing
```

## Three traps these encode

**Percentages hide counts.**
`note_on/gate/specificity` is a per-element rate over `16 lanes x 8 fingers = 128` rest
positions per tick.
On a 0-100 chart, 98% and 99.9% look close, yet they differ by 20x in audible noise.
A 98% specificity equals ~2.5 spurious note-ons on each tick.
`tb_read.py` prints that count next to the series.

**A MIDI event is not a representation event.**
Counting `ProgramChange` messages answers a question the model never sees.
The parse keeps a running `active_instruments[16]` array and stamps it onto each note-on.
It back-fills the first note's stamp to musical step 0 and forward-fills each later stamp to
the end of the song.

As a result, a program change with no note after it is invisible.
A muted channel holds no instrument for the whole song, and a sounding channel keeps one from
musical step 0.
`instrument_changes.py` reproduces this pipeline instead of counting messages.
Its sounding-channel total matches 4902.
Treat that match as its regression check when you edit the script.

**Guessed file offsets fail without an error.**
In a `.bpk` file, `data_offsets` is relative to the tensor blob start, not the file start.
The length prefix is not a plain `u32`.
Guessing the blob base returns plausible floats from a neighbor tensor, such as a wrong
`rim_copy_scale`.
`bpk_read.load` derives the exact base as `len(file) - max(end offset)`.

Similarly, `midi_stat.py` detects diagnostic phase markers by structure (a marker key struck
by all 16 channels on one MIDI tick).
It does not subtract a fixed count per channel.
A free-run render has an extra C5 switch marker.
