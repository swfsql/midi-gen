#!/usr/bin/env python3
"""Run a queue file on one Colab GPU VM (L4 or T4), then pull & merge runs via Drive.

usage: colab/qpush.py [--no-drive] [--keep] <session> <queue-file>

Create a session first: `colab new -s <session> --gpu T4` (prefer T4 for cost efficiency)
Run in background on this host: `nohup colab/qpush.py <session> <queue-file> >> colab/<session>.log 2>&1 &`
"""
import json
import os
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
os.environ.setdefault("GDRIVE_DIR", "/shared/projects/burn-mamba/.gdrive")
sys.path.insert(0, HERE)

CHUNK = 4 * 1024 * 1024
CORPUS_ROOT = "/shared/data/runescape"
USAGE = "usage: colab/qpush.py [--no-drive] [--keep] <session> <queue-file>"


def say(msg):
    print(msg, flush=True)


def colab(*args, capture=True):
    return subprocess.run(["colab", *args], capture_output=capture, text=True)


def upload(session, local, remote):
    for attempt in range(3):
        r = colab("upload", "-s", session, local, remote)
        if r.returncode == 0:
            return
        say(f"retry {remote} ({attempt + 1}): {r.stderr.strip() or r.stdout.strip()}")
    sys.exit(f"upload failed: {local} -> {remote}")


def upload_parts(session, archive, remote_prefix):
    n = 0
    with open(archive, "rb") as f:
        while buf := f.read(CHUNK):
            part = f"{archive}.part{n:03d}"
            with open(part, "wb") as p:
                p.write(buf)
            upload(session, part, f"{remote_prefix}_{n:03d}")
            say(f"uploaded {remote_prefix}_{n:03d} ({len(buf) // 1024} KB)")
            n += 1


def exec_job(session, stage, job, stream):
    path = os.path.join(stage, "qjob.json")
    with open(path, "w") as f:
        json.dump(job, f)
    upload(session, path, "/content/qjob.json")
    cmd = ["colab", "exec", "-s", session, "--timeout", "0", "-f", os.path.join(HERE, "run_queue_fg.py")]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in proc.stdout:
        lines.append(line.rstrip("\n"))
        if stream:
            print(line, end="", flush=True)
    return lines, proc.wait()


def marker(lines, key):
    values = [line.split("=", 1)[1].strip() for line in lines if line.startswith(key + "=")]
    return values[-1] if values else None


def drive_here():
    try:
        import gdrive

        gdrive.root_id()
    except BaseException as e:
        sys.exit(f"Drive check failed here ({e}). Fix Drive or pass --no-drive.")


def upload_drive_client(session):
    import gdrive

    files = [(os.path.join(HERE, "gdrive.py"), "gdrive.py")] + [
        (os.path.join(gdrive.creds_dir(), name), name) for name in ("client.json", "token.json", "state.json")
    ]
    for local, name in files:
        upload(session, local, f"/content/gdrive-{name}")
    say("uploaded Drive client and credentials")


def download_and_stop(session, batch, remote, keep):
    from qpull import merge

    out_dir = os.path.join(HERE, "out", batch)
    os.makedirs(out_dir, exist_ok=True)
    local = os.path.join(out_dir, os.path.basename(remote))
    r = colab("download", "-s", session, remote, local)
    downloaded = r.returncode == 0 and os.path.exists(local)
    if downloaded:
        with tarfile.open(local) as tar:
            tar.extractall(out_dir, filter="data")
        merged = merge(out_dir)
        say(f"merged {len(merged)} runs from {out_dir}")
        if merged:
            subprocess.run(["python3", "summ.py", *merged], cwd=WS)
    else:
        say(f"download failed: {r.stderr.strip() or r.stdout.strip()}")
    if keep:
        say(f"--keep: session {session} STILL RUNNING — stop with: colab stop -s {session}")
    elif downloaded:
        colab("stop", "-s", session, capture=False)
        say(f"stopped {session}")
    else:
        say(f"session {session} stays up: download {remote}, then colab stop -s {session}")


def main():
    args = sys.argv[1:]
    flags = set()
    while args and args[0] in ("--no-drive", "--keep"):
        flags.add(args.pop(0))
    if len(args) != 2:
        sys.exit(USAGE)
    keep = "--keep" in flags
    use_drive = "--no-drive" not in flags
    if keep and not use_drive:
        sys.exit("--no-drive --keep refused.")
    session, qfile = args
    lines = [ln.strip() for ln in open(qfile).read().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        sys.exit(f"{qfile} has no job lines")
    if use_drive:
        drive_here()

    tag_file = os.path.join(WS, "bin", "midi-gen.txt")
    if not os.path.exists(tag_file):
        sys.exit(f"missing {tag_file}; write 'tag: <ver>-<sha>' next to bin/midi-gen")
    tag = next(line[5:].strip() for line in open(tag_file) if line.startswith("tag: "))

    batch = f"{time.strftime('%Y%m%d-%H%M%S')}-{session}"
    stage = f"/tmp/rs-colab-push-{batch}"
    os.makedirs(stage)
    with open(os.path.join(stage, "queue.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    light = os.path.join(stage, "light.tgz")
    with tarfile.open(light, "w:gz") as tar:
        for name in sorted(os.listdir(WS)):
            if name.endswith((".sh", ".py")) or name == "cubecl.toml":
                tar.add(os.path.join(WS, name), arcname=name)
        tar.add(os.path.join(WS, "cfg"), arcname="cfg")
        tar.add(os.path.join(stage, "queue.txt"), arcname="queue.txt")
    say(f"batch {batch}, tag {tag}, light payload {os.path.getsize(light) // 1024} KB")
    upload_parts(session, light, f"/content/qpay-{batch}-light")
    if use_drive:
        upload_drive_client(session)

    job = {"batch": batch, "tag": tag, "phase": "probe", "drive": use_drive}
    probe, rc = exec_job(session, stage, job, stream=True)
    need_bin = marker(probe, "NEED_BIN")
    need_corpus = marker(probe, "NEED_CORPUS")
    if rc != 0 or need_bin is None:
        sys.exit(f"probe failed (rc={rc}): session {session} stays up")
    if use_drive and marker(probe, "DRIVE_OK") != "1":
        colab("stop", "-s", session, capture=False)
        sys.exit(f"DRIVE_OK=0 on VM: stopped {session}.")
    job.update(unassign=use_drive and not keep)

    if need_corpus == "1":
        corpus_tgz = os.path.join(stage, "runescape-mids.tgz")
        with tarfile.open(corpus_tgz, "w:gz") as tar:
            for fn in sorted(os.listdir(CORPUS_ROOT)):
                if fn.endswith(".mid"):
                    tar.add(os.path.join(CORPUS_ROOT, fn), arcname=fn)
        say(f"uploading corpus ({os.path.getsize(corpus_tgz) // 1024} KB)")
        upload_parts(session, corpus_tgz, f"/content/qpay-{batch}-corpus")

    if need_bin == "1":
        binary = os.path.join(stage, "bin.tgz")
        with tarfile.open(binary, "w:gz") as tar:
            for name in ("midi-gen", "midi-gen.txt"):
                tar.add(os.path.join(WS, "bin", name), arcname=f"bin/{name}")
        say(f"uploading binary ({os.path.getsize(binary) // (1024 * 1024)} MB)")
        upload_parts(session, binary, f"/content/qpay-{batch}-bin")

    mode = "drive" if use_drive else "no-drive"
    with open(os.path.join(HERE, "qbatches.txt"), "a") as f:
        f.write(f"== {batch} {session} {tag} {mode}\n" + "\n".join(lines) + "\n")
    out_lines, rc = exec_job(session, stage, dict(job, phase="run"), stream=True)
    remote = marker(out_lines, "OUT_ARCHIVE")
    drive_copy = marker(out_lines, "DRIVE_COPY")
    if rc != 0 or remote is None:
        sys.exit(f"run failed (rc={rc}): check {session}")
    if not drive_copy:
        download_and_stop(session, batch, remote, keep)
        return
    if keep:
        say(f"--keep: session {session} STILL RUNNING — stop with: colab stop -s {session}")
    else:
        say("VM released itself; pulling from Drive...")
    from qpull import pull

    pull([batch])


if __name__ == "__main__":
    main()
