#!/usr/bin/env python3
"""Read a run's TensorBoard scalars without TensorBoard installed.

`StepMetrics::scalar_planes` writes each series to `<logdir>/<chart>/<series>`.
The tree under `ar-tensorboard/` is two levels deep, and each leaf holds
`events.out.tfevents.*` files (one per launch across the `max_runtime_secs` restart loop).
This script reads all of them in training-step order.

Both parsers use only the Python standard library because neither `tensorboard` nor `protobuf`
is installed on the training host:

  * **tfrecord** frame: `u64 length | u32 masked-crc of length | payload | u32 crc`.
    Both CRCs are skipped.
  * **protobuf** subset for `Event { step, Summary { Value { tag, simple_value } } }`.
    Unknown fields are skipped by wire type instead of failing.

The default report prints each series's first value, last value, and trailing mean.
Percentages are logged as 0-100 (`scalar_planes` scales values in `[0, 1]`), so a
specificity of `98.24` means a 1.76% per-element false-positive rate.

Usage
-----
    scripts/tb_read.py ART/ar-tensorboard                        # every series
    scripts/tb_read.py ART/ar-tensorboard gate joint/changed     # substring filters
    scripts/tb_read.py ART/ar-tensorboard --trend note_on/gate/specificity
    scripts/tb_read.py ART/ar-tensorboard --csv joint/changed/isolated > out.csv

As a module:
    from tb_read import series
    points = series("ART/ar-tensorboard/note_on/gate/specificity")  # [(step, value), ...]
"""

import glob
import os
import struct
import sys

# `note_on/gate/specificity` is `E[1 - sigmoid(note gate)]` over resting fingers.
# Expected sampled false note-ons per grid tick is `LANES * FINGERS * (1 - specificity)`.
# With 128 rest fingers, 98% specificity equals ~2.5 spurious onsets per tick.
REST_SLOTS = 16 * 8


# ---------------------------------------------------------------- tfrecord + protobuf


def _records(path):
    """Yield each tfrecord payload in an `events.out.tfevents.*` file."""
    data = open(path, "rb").read()
    i = 0
    while i + 12 <= len(data):
        (n,) = struct.unpack("<Q", data[i : i + 8])
        i += 12  # 8-byte length + 4-byte masked crc of the length
        if i + n + 4 > len(data):
            break  # torn tail: the process was killed mid-write
        yield data[i : i + n]
        i += n + 4  # payload + 4-byte masked crc of the payload


def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        if not c & 0x80:
            return r, i
        s += 7


def _fields(b):
    """Yield `(field_number, wire_type, value)` for one protobuf message.

    `value` is an int for varints or bytes for length-delimited and fixed-width fields.
    Every wire type is consumed so an unknown field does not desync the stream.
    """
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        field, wire = key >> 3, key & 7
        if wire == 0:
            v, i = _varint(b, i)
        elif wire == 1:
            v, i = b[i : i + 8], i + 8
        elif wire == 2:
            n, i = _varint(b, i)
            v, i = b[i : i + n], i + n
        elif wire == 5:
            v, i = b[i : i + 4], i + 4
        else:
            return  # groups (3/4) are not emitted by the event writer
        yield field, wire, v


def _event(record):
    """`Event` -> `(step, [(tag, simple_value)])`. Field 2 = step, field 5 = Summary."""
    step, values = None, []
    for field, wire, v in _fields(record):
        if field == 2 and wire == 0:
            step = v
        elif field == 5 and wire == 2:
            for f2, w2, v2 in _fields(v):  # Summary: field 1 = repeated Value
                if f2 == 1 and w2 == 2:
                    tag = simple = None
                    for f3, w3, v3 in _fields(v2):  # Value: 1 = tag, 2 = simple_value
                        if f3 == 1 and w3 == 2:
                            tag = v3.decode("utf8", "replace")
                        elif f3 == 2 and w3 == 5:
                            (simple,) = struct.unpack("<f", v3)
                    if simple is not None:
                        values.append((tag, simple))
    return step, values


def series(directory):
    """Return all `(step, value)` points in one series directory, sorted by training step.

    Each launch of the training process opens a new `events.out.tfevents.*` file in the same
    directory, so a resumed run interleaves them in training-step order.
    """
    points = []
    for f in sorted(glob.glob(os.path.join(directory, "events.out.tfevents.*"))):
        for record in _records(f):
            step, values = _event(record)
            for _tag, value in values:
                points.append((step or 0, value))
    points.sort(key=lambda p: p[0])
    return points


def find_series(root):
    """Return `{"chart/name/series": directory}` for every leaf under `ar-tensorboard`."""
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "*", "*", "*"))):
        if os.path.isdir(d):
            out["/".join(d.split(os.sep)[-3:])] = d
    return out


# ---------------------------------------------------------------- reporting


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def print_summary(root, filters, tail=200):
    found = find_series(root)
    # When a run omits `note_on/false_ons`, estimate the count from `gate/specificity`
    # assuming all 128 fingers rest. Logged `false_ons` series count actual rest fingers
    # and split by voiced vs muted lane.
    estimate = not any(n.startswith("note_on/false_ons/") for n in found)
    print(f"{'series':<38} {'n':>7} {'first':>10} {'last':>10} {'mean(last %d)' % tail:>14}")
    for name, d in found.items():
        if filters and not any(f in name for f in filters):
            continue
        p = series(d)
        if not p:
            continue
        print(
            f"{name:<38} {len(p):>7} {p[0][1]:>10.4f} {p[-1][1]:>10.4f} "
            f"{_mean([v for _s, v in p[-tail:]]):>14.4f}"
        )
        if estimate and name.endswith("gate/specificity"):
            spurious = REST_SLOTS * (1 - _mean([v for _s, v in p[-tail:]]) / 100.0)
            print(
                f"{'':<38} {'':>7} => ~{spurious:.2f} sampled false note-ons per grid tick "
                f"(estimated; {REST_SLOTS} rest slots)"
            )


def print_trend(root, filters, buckets=8, window=200):
    """Print values at evenly spaced points across the run."""
    for name, d in find_series(root).items():
        if filters and not any(f in name for f in filters):
            continue
        p = series(d)
        if not p:
            continue
        print(name)
        for k in range(buckets + 1):
            i = min(len(p) - 1, int(k / buckets * len(p)))
            lo = max(0, i - window)
            print(
                f"   {100 * k / buckets:>5.0f}% of run  step={p[i][0]:>7}  "
                f"mean={_mean([v for _s, v in p[lo:i + 1]]):>10.4f}"
            )


def print_csv(root, filters):
    for name, d in find_series(root).items():
        if filters and not any(f in name for f in filters):
            continue
        for step, value in series(d):
            print(f"{name},{step},{value}")


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    root, mode, filters = argv[0], "summary", []
    for a in argv[1:]:
        if a == "--trend":
            mode = "trend"
        elif a == "--csv":
            mode = "csv"
        else:
            filters.append(a)
    {"summary": print_summary, "trend": print_trend, "csv": print_csv}[mode](root, filters)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
