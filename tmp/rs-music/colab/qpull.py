#!/usr/bin/env python3
"""Pull finished Colab batches for rs-music from Drive and merge into tmp/rs-music/runs/.

usage: colab/qpull.py [<batch> ...]
"""
import json
import os
import shutil
import subprocess
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
os.environ.setdefault("GDRIVE_DIR", "/shared/projects/burn-mamba/.gdrive")
sys.path.insert(0, HERE)
import gdrive  # noqa: E402

OUT = "rs-music/out"
PULLED = os.path.join(HERE, "pulled.txt")


def say(msg):
    print(msg, flush=True)


def merge(out_dir):
    merged = []
    for kind in ("runs", "cfg"):
        src = os.path.join(out_dir, kind)
        if not os.path.isdir(src):
            continue
        for name in sorted(os.listdir(src)):
            dst = os.path.join(WS, kind, name)
            if os.path.exists(dst):
                say(f"exists: {kind}/{name} (kept in {src}/{name})")
                continue
            shutil.copytree(os.path.join(src, name), dst)
            if kind == "runs":
                merged.append(name)
    return merged


def pulled():
    return set(open(PULLED).read().split()) if os.path.exists(PULLED) else set()


def pull(only=None):
    folder = gdrive.resolve(OUT)
    if folder is None:
        say(f"no {OUT} on Drive yet")
        return []
    done = sorted(f["name"][:-len(".done")] for f in gdrive.children(folder) if f["name"].endswith(".done"))
    todo = [b for b in done if (b in only if only else b not in pulled())]
    if only:
        for b in only:
            if b not in done:
                say(f"{b}: no manifest on Drive")
    say(f"{len(done)} batches on Drive, {len(todo)} to pull")
    out = []
    for batch in todo:
        out_dir = os.path.join(HERE, "out", batch)
        os.makedirs(out_dir, exist_ok=True)
        manifest_path = os.path.join(out_dir, "manifest.json")
        gdrive.get(f"{OUT}/{batch}.done", manifest_path)
        m = json.load(open(manifest_path))
        local = os.path.join(out_dir, os.path.basename(m["archive"]))
        gdrive.get(m["archive"], local)
        if os.path.getsize(local) != m["bytes"]:
            say(f"{batch}: size mismatch ({os.path.getsize(local)} vs {m['bytes']})")
            continue
        with tarfile.open(local) as tar:
            tar.extractall(out_dir, filter="data")
        merged = merge(out_dir)
        say(f"{batch}: merged {len(merged)} runs ({', '.join(merged) or 'none'})")
        if merged:
            subprocess.run(["python3", "summ.py", *merged], cwd=WS)
        with open(PULLED, "a") as f:
            f.write(batch + "\n")
        out.append(batch)
    return out


def main():
    args = sys.argv[1:]
    if any(a.startswith("-") for a in args):
        sys.exit(__doc__)
    pull(args or None)


if __name__ == "__main__":
    main()
