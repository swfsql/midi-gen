#!/usr/bin/env python3
"""Read tensors straight out of a burnpack `.bpk` checkpoint, without burn.

Small scalar parameters are often the fastest way to answer "what did the model actually
decide?" — questions the loss curves cannot answer. Worked examples on this model:

    rim_copy_scale     [10]  per-rim-gate-slot beta on the rim copy. Init 6.0; if it
                             GREW the rim copy is load-bearing, if it decayed the temporal path
                             took over. A rest finger's note-gate floor is
                             `sigmoid(-beta * g_rim_copy)`, so this sets how quiet silence can
                             possibly be.
    sil_proj.bias      [8]   the memoryless silence veto's per-finger bias. `sigmoid(bias)`
                             near 1 means the silence gate sits wide open and is doing nothing.
    rim_gate_proj.bias [2*slots]  first half g_tmp, second half g_rim_copy.
    *_tied.scale       [1]   the learnable output scale a weight tie keeps. Far from 1 means
                             the tie is fighting a magnitude mismatch between the rims.

Format: `"NRUB"` magic, a CBOR header at byte offset 10 mapping
`tensors -> {name: {dtype, shape, data_offsets, param_id}}`, then the raw little-endian
tensor blob.

**The one trap**: `data_offsets` are relative to the START OF THE BLOB, not the file, and the
header length in the prefix is not a plain u32 you can trust. Guessing the blob offset does
not fail loudly — it returns plausible-looking floats from a neighbouring tensor. `load()`
derives it as `len(file) - max(end offset)`, which is exact because the last tensor's data
ends at the last byte of the file.

Usage
-----
    scripts/bpk_read.py ART/ar-model.bpk                    # every tensor: shape + stats
    scripts/bpk_read.py ART/ar-model.bpk rim_copy_scale sil_ # substring filters, values shown
    scripts/bpk_read.py ART/ar-model.bpk --names             # names only

As a module:
    from bpk_read import load, get
    blob, meta, base = load("ART/ar-model.bpk")
    values, shape = get(blob, meta, base, "rim_copy_scale")
"""

import struct
import sys

# Values of `dtype` seen in these checkpoints, mapped to (struct code, byte width).
DTYPES = {"F32": ("f", 4), "F64": ("d", 8), "I64": ("q", 8), "I32": ("i", 4)}

HEADER_OFFSET = 10  # where the CBOR map starts, after the "NRUB" magic + prefix


# ---------------------------------------------------------------- CBOR


def _cbor(b, i):
    """Decode one CBOR item at `i`, returning `(value, next_index)`.

    Covers the major types burn's header uses: unsigned/negative ints, byte and text strings,
    arrays and maps (definite and indefinite length), floats and simple values.
    """
    head = b[i]
    i += 1
    major, arg = head >> 5, head & 0x1F
    if arg < 24:
        value = arg
    elif arg == 24:
        value, i = b[i], i + 1
    elif arg == 25:
        value, i = struct.unpack(">H", b[i : i + 2])[0], i + 2
    elif arg == 26:
        value, i = struct.unpack(">I", b[i : i + 4])[0], i + 4
    elif arg == 27:
        value, i = struct.unpack(">Q", b[i : i + 8])[0], i + 8
    elif arg == 31:
        value = None  # indefinite length, terminated by 0xFF
    else:
        raise ValueError(f"reserved CBOR additional info {arg}")

    if major == 0:
        return value, i
    if major == 1:
        return -1 - value, i
    if major == 2:
        return b[i : i + value], i + value
    if major == 3:
        return b[i : i + value].decode("utf8"), i + value
    if major in (4, 5):
        out = [] if major == 4 else {}
        n = 0
        while True:
            if value is None:
                if b[i] == 0xFF:
                    i += 1
                    break
            elif n >= value:
                break
            if major == 4:
                item, i = _cbor(b, i)
                out.append(item)
            else:
                k, i = _cbor(b, i)
                v, i = _cbor(b, i)
                out[k] = v
            n += 1
        return out, i
    if major == 7:
        if arg == 25:
            return struct.unpack(">e", b[i - 2 : i])[0], i
        if arg == 26:
            return struct.unpack(">f", b[i - 4 : i])[0], i
        if arg == 27:
            return struct.unpack(">d", b[i - 8 : i])[0], i
        return {20: False, 21: True, 22: None}.get(arg), i
    raise ValueError(f"unsupported CBOR major type {major}")


# ---------------------------------------------------------------- api


def load(path):
    """`(file bytes, tensor metadata, blob base offset)`.

    The base offset is DERIVED, never guessed — see the module docstring.
    """
    data = open(path, "rb").read()
    if data[0:4] != b"NRUB":
        raise ValueError(f"{path}: not a burnpack (magic {data[0:4]!r})")
    header, _end = _cbor(data, HEADER_OFFSET)
    meta = header["tensors"]
    base = len(data) - max(m["data_offsets"][1] for m in meta.values())
    return data, meta, base


def get(data, meta, base, name):
    """One tensor as `(flat tuple of values, shape)`."""
    m = meta[name]
    code, width = DTYPES[m["dtype"]]
    start, end = m["data_offsets"]
    n = (end - start) // width
    values = struct.unpack(f"<{n}{code}", data[base + start : base + end])
    return values, m["shape"]


# ---------------------------------------------------------------- cli


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    path, filters = argv[0], [a for a in argv[1:] if a != "--names"]
    names_only = "--names" in argv[1:]
    data, meta, base = load(path)

    if names_only:
        for name in sorted(meta):
            if not filters or any(f in name for f in filters):
                print(name)
        return 0

    total = 0
    for name in sorted(meta):
        m = meta[name]
        n = 1
        for d in m["shape"]:
            n *= d
        total += n
        if filters and not any(f in name for f in filters):
            continue
        values, shape = get(data, meta, base, name)
        stats = (
            f"mean={sum(values) / len(values):>9.4f} "
            f"min={min(values):>9.4f} max={max(values):>9.4f}"
        )
        print(f"{name:<52} {str(shape):<16} {stats}")
        # Small tensors are the interesting ones — print them outright when asked for by name.
        if filters and len(values) <= 32:
            print(f"{'':<52} {['%.4f' % v for v in values]}")
    print(f"-- {len(meta)} tensors, {total:,} parameters")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
