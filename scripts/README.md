# scripts/

Read-only analysis helpers for a training run's artifacts. Python 3, **no third-party
dependencies** — the training host has neither `mido` nor `tensorboard` nor `protobuf`, so
each script carries the ~60 lines of format parsing it needs. Nothing here writes to an
artifacts dir or touches the model.

The one exception is `lane_diag.py`, which needs **numpy**: it reduces whole logit tensors
(millions of floats) rather than the handful of scalars the others read, and pure Python is
the wrong tool for that. Everything else stays dependency-free.

Each file's module docstring is the real documentation (`--help`, or just read the top of the
file). This is the index.

| script | reads | reach for it when |
|---|---|---|
| `midi_stat.py` | `*.mid` renders | "what would I actually hear?" — the metrics decode by argmax, generation samples |
| `tb_read.py` | `ar-tensorboard/` | a series' value or trend, without launching TensorBoard |
| `bpk_read.py` | `ar-model.bpk` | "what did the model decide?" — small learned scalars the loss curves cannot show |
| `lane_diag.py` ⚠ | `lane-diag/` + `lane-diag-free/` dumps (`--lane-diag`) | **needs numpy** — does one lane's material end up on another (`BACKLOG.md` open item 1)? |

```bash
ART=/shared/artifacts/HAR-032

# Score renders against the ground truth. `spurious` = onsets on lanes that are SILENT in the
# reference span; on a teacher-forced render those cannot be drift, so they are the per-tick
# distribution's false positives. `voiced` = onsets on the lanes that genuinely sound.
# Falling spurious with steady voiced = a threshold problem; both falling = a knowledge problem.
scripts/midi_stat.py --against "$ART/quantized-song-0-0.mid" "$ART/ar-sample-e*/teacher-forced-0-0.mid"

# Each sample dir holds BOTH decodes of each render: the plain name is sampled, the `-argmax`
# sibling is the deterministic one the frontier metrics actually score. Comparing the pair at
# one checkpoint is the calibration readout — same model, same span, same span of truth, so
# the whole difference is the distribution's spread around its own mode.
scripts/midi_stat.py --against "$ART/quantized-song-0-0.mid" \
  "$ART/ar-sample-e10595-it14006/teacher-forced-0-0.mid" \
  "$ART/ar-sample-e10595-it14006/teacher-forced-argmax-0-0.mid"

# Per-channel dump of one file (onsets, median duration, 1-tick share, programs).
scripts/midi_stat.py "$ART/ar-sample-e10595-it14006/generation-0-0.mid"

# Every logged series, or a filtered set. `gate/specificity` also prints itself as the
# expected number of sampled false note-ons per grid tick, which is the number that matters.
scripts/tb_read.py "$ART/ar-tensorboard"
scripts/tb_read.py "$ART/ar-tensorboard" note_on/gate joint/changed
scripts/tb_read.py "$ART/ar-tensorboard" --trend note_on/gate/specificity   # is it rotting?

# Learned scalars. Named tensors of <= 32 elements are printed outright.
scripts/bpk_read.py "$ART/ar-model.bpk" copy_scale sil_proj.bias _tied.scale
scripts/bpk_read.py "$ART/ar-model.bpk" --names

# Lane identity (open item 1). One run writes BOTH halves — the teacher-forced per-tick
# distribution and the free run's own trajectory; no training, and only the free half emits .mid:
#   cargo run --release --features "backend-cuda,fusion" -- --lane-diag --artifacts-path "$ART"
# then analyse either as many times as you like, for free:
scripts/lane_diag.py "$ART/lane-diag" --model "$ART/ar-model.bpk"   # propensity: does it leak?
scripts/lane_diag.py "$ART/lane-diag-free"                          # consequence: does it stick?
```

## Two traps these encode

**Percentages hide counts.** `note_on/gate/specificity` is a per-element rate over
`16 lanes x 8 fingers = 128` rest slots per tick, so 98% and 99.9% look identical on a 0-100
chart and differ by 20x in audible noise: 98% is ~2.5 spurious note-ons *every tick*. `tb_read`
prints that conversion next to the series.

**Guessed file offsets fail silently.** A `.bpk`'s `data_offsets` are relative to the start of
the tensor blob, not the file, and the length prefix is not a plain u32. Guessing the blob base
returns plausible-looking floats read out of a neighbouring tensor — a decayed-looking
`copy_scale` that is really someone else's weights. `bpk_read.load` derives the base as
`len(file) - max(end offset)`, which is exact. Likewise `midi_stat` strips the diagnostic phase
markers structurally (a marker key struck by all 16 channels on one tick) rather than
subtracting a fixed count per channel, because a free-run render carries the extra C5
teacher->free-run marker that a teacher-forced one does not.
