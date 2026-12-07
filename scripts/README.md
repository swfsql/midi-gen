# scripts/

Read-only analysis helpers for a training run's artifacts and for the corpus. Python 3,
**no third-party dependencies by default** — the training host has neither `mido` nor
`tensorboard` nor `protobuf`, so each script carries the ~60 lines of format parsing it
needs. Nothing here writes to an artifacts dir or touches the model.

Two exceptions, both declared in **`requirements.txt`** (`pip install -r
scripts/requirements.txt` — the box does not preserve pip installs, so expect to redo this):
`lane_diag.py` needs **numpy** because it reduces whole logit tensors (millions of floats)
rather than the handful of scalars the others read, and `instrument_changes.py` needs
**mido** because it re-derives the parse's own semantics over all 415 files and hand-rolling
a second SMF reader would just be a second place for them to drift.

Each file's module docstring is the real documentation (`--help`, or just read the top of the
file). This is the index.

| script | reads | reach for it when |
|---|---|---|
| `midi_stat.py` | `*.mid` renders | "what would I actually hear?" — the metrics decode by argmax, generation samples |
| `tb_read.py` | `ar-tensorboard/` | a series' value or trend, without launching TensorBoard |
| `bpk_read.py` | `ar-model.bpk` | "what did the model decide?" — small learned scalars the loss curves cannot show |
| `lane_diag.py` ⚠ | `lane-diag/` + `lane-diag-free/` dumps (`--lane-diag`) | **needs numpy** — does one lane's material end up on another (`BACKLOG.md` open item 1)? |
| `instrument_changes.py` ⚠ | the corpus `.mid` files | **needs mido** — how often does a channel change instrument mid-song, and where in the song? |

```bash
ART=<artifacts>/HAR-032
CORPUS=<corpus>

# Score renders against the ground truth. `spurious` = onsets on channels that are SILENT in the
# reference span; on a teacher-forced render those cannot be drift, so they are the per-tick
# distribution's false positives. `voiced` = onsets on the channels that genuinely sound.
# Falling spurious with steady voiced = a threshold problem; both falling = a knowledge problem.
scripts/midi_stat.py --against "$ART/quantized-song-0-0.mid" "$ART/ar-sample-e*/teacher-forced-0-0.mid"

# Each sample dir holds BOTH decodes of each render: the plain name is sampled, the `-argmax`
# sibling is the deterministic one the frontier metrics actually score. Comparing the pair at
# one checkpoint measures the calibration — same model, same span, same span of truth, so
# the whole difference is the distribution's spread around its own mode.
scripts/midi_stat.py --against "$ART/quantized-song-0-0.mid" \
  "$ART/ar-sample-e10595-it14006/teacher-forced-0-0.mid" \
  "$ART/ar-sample-e10595-it14006/teacher-forced-argmax-0-0.mid"

# Per-channel dump of one file (onsets, median duration, 1-musical-step share, programs).
scripts/midi_stat.py "$ART/ar-sample-e10595-it14006/generation-0-0.mid"

# Every logged series, or a filtered set. `gate/specificity` also prints itself as the
# expected number of sampled false note-ons per grid tick, which is the number that matters.
scripts/tb_read.py "$ART/ar-tensorboard"
scripts/tb_read.py "$ART/ar-tensorboard" note_on/gate joint/changed
scripts/tb_read.py "$ART/ar-tensorboard" --trend note_on/gate/specificity   # is it rotting?

# Learned scalars. Named tensors of <= 32 elements are printed outright.
scripts/bpk_read.py "$ART/ar-model.bpk" rim_copy_scale sil_proj.bias _tied.scale
scripts/bpk_read.py "$ART/ar-model.bpk" --names

# Lane identity (open item 1). One run writes BOTH halves — the teacher-forced per-tick
# distribution and the free run's own trajectory; no training, and only the free half emits .mid:
#   cargo run --release --features "backend-cuda,fusion" -- --lane-diag --artifacts-path "$ART" --corpus "$CORPUS"
# then analyse either as many times as you like, for free:
scripts/lane_diag.py "$ART/lane-diag" --model "$ART/ar-model.bpk"   # propensity: does it leak?
scripts/lane_diag.py "$ART/lane-diag-free"                          # consequence: does it stick?

# Corpus question, no run needed (~90 s over 415 files). `$CORPUS` is the directory that a
# run reads with `--corpus`. The full set is in its `bak/`.
scripts/instrument_changes.py --dir "$CORPUS/bak"
scripts/instrument_changes.py --dir "$CORPUS/bak" --verbose   # per-song listing
```

## Three traps these encode

**Percentages hide counts.** `note_on/gate/specificity` is a per-element rate over
`16 lanes x 8 fingers = 128` rest slots per tick, so 98% and 99.9% look identical on a 0-100
chart and differ by 20x in audible noise: 98% is ~2.5 spurious note-ons *every tick*. `tb_read`
prints that conversion next to the series.

**A MIDI event is not a representation event.** Counting `ProgramChange` messages answers a
question the model never sees: the parse keeps a running `active_instruments[16]`, stamps it
onto each *note-on*, back-fills the first note's stamp to musical step 0 and forward-fills every
later one to the end of the song. So a program change with no note after it is invisible, a
silent channel is no-instrument for the whole song, and a sounding one carries an instrument
from musical step 0. `instrument_changes.py` reproduces that pipeline rather than counting
messages, which is why its sounding-channel total lands on the documented 4902 exactly — treat
that agreement as
the script's regression test if you edit it.

**Guessed file offsets fail silently.** A `.bpk`'s `data_offsets` are relative to the start of
the tensor blob, not the file, and the length prefix is not a plain u32. Guessing the blob base
returns plausible-looking floats read out of a neighbouring tensor — a decayed-looking
`rim_copy_scale` that is really someone else's weights. `bpk_read.load` derives the base as
`len(file) - max(end offset)`, which is exact. Likewise `midi_stat` strips the diagnostic phase
markers structurally (a marker key struck by all 16 channels on one MIDI tick) rather than
subtracting a fixed count per channel, because a free-run render carries the extra C5
teacher->free-run marker that a teacher-forced one does not.
