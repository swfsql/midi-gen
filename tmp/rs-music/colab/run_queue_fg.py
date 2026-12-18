"""Colab VM runner for tmp/rs-music/colab/qpush.py.

Runs on the Colab VM via `colab exec -s <session> --timeout 0 -f colab/run_queue_fg.py`.
Caches binary + 3.4 MB MIDI corpus in Google Drive (`rs-music/{bin,corpus,out}`),
emits 60s heartbeats to prevent idle reclaim, uploads output archive + manifest to Drive
(retrying 30 min on failure), deletes Drive creds, and releases the VM (`runtime.unassign()`).
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

JOB = "/content/qjob.json"
WS = "/content/ws"
CORPUS_DIR = "/content/corpus"
GDRIVE = "/content/.gdrive"
DRIVE_CORPUS = "rs-music/corpus/runescape-mids.tgz"
DRIVE_BIN = "rs-music/bin"
DRIVE_OUT = "rs-music/out"
HEARTBEAT = 60
RETRY_EVERY = 120
RETRY_WINDOW = 1800

_drive = None
_queue_started = False


def say(msg):
    print(msg, flush=True)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())


def setup_drive():
    global _drive
    os.makedirs(GDRIVE, mode=0o700, exist_ok=True)
    for name in ("client.json", "token.json", "state.json", "gdrive.py"):
        src = f"/content/gdrive-{name}"
        if os.path.exists(src):
            os.replace(src, os.path.join(GDRIVE, name))
            os.chmod(os.path.join(GDRIVE, name), 0o600)
    if not os.path.exists(os.path.join(GDRIVE, "gdrive.py")):
        say("drive: no client uploaded")
        return False
    os.environ["GDRIVE_DIR"] = GDRIVE
    sys.path.insert(0, GDRIVE)
    try:
        import gdrive

        gdrive.root_id()
        _drive = gdrive
    except BaseException as e:
        say(f"drive: access check failed: {e}")
        _drive = None
    return _drive is not None


def dcall(what, fn, *args):
    if _drive is None:
        return None
    try:
        return fn(*args)
    except BaseException as e:
        say(f"drive: {what} failed: {e}")
        return None


def wipe_drive_credentials():
    shutil.rmtree(GDRIVE, ignore_errors=True)
    for path in glob.glob("/content/gdrive-*"):
        os.remove(path)


def tag_of(info):
    if not os.path.exists(info):
        return None
    for line in open(info):
        if line.startswith("tag: "):
            return line[5:].strip()
    return None


def drive_has_bin(tag):
    if _drive is None:
        return False
    if not dcall("find bin", _drive.find, f"{DRIVE_BIN}/{tag}/midi-gen"):
        return False
    probe = f"/content/qprobe-{os.getpid()}.txt"
    if dcall("get midi-gen.txt", _drive.get, f"{DRIVE_BIN}/{tag}/midi-gen.txt", probe) is None and not os.path.exists(probe):
        return False
    ok = tag_of(probe) == tag
    os.remove(probe)
    return ok


def drive_has_corpus():
    if _drive is None:
        return False
    return bool(dcall("find corpus", _drive.find, DRIVE_CORPUS))


def join_parts(pattern, out):
    parts = sorted(glob.glob(pattern))
    if not parts:
        sys.exit(f"no uploaded parts match {pattern}")
    with open(out, "wb") as f:
        for p in parts:
            with open(p, "rb") as part:
                shutil.copyfileobj(part, f)
    return out


def install_bin(job):
    tag = job["tag"]
    dst = os.path.join(WS, "bin")
    os.makedirs(dst, exist_ok=True)
    if tag_of(os.path.join(dst, "midi-gen.txt")) != tag:
        got = drive_has_bin(tag) and all(
            dcall(f"get {name}", _drive.get, f"{DRIVE_BIN}/{tag}/{name}", os.path.join(dst, name)) is not None
            or os.path.exists(os.path.join(dst, name))
            for name in ("midi-gen", "midi-gen.txt")
        )
        if got and tag_of(os.path.join(dst, "midi-gen.txt")) == tag:
            say(f"binary {tag}: from Drive cache")
        else:
            archive = join_parts(f"/content/qpay-{job['batch']}-bin_*", "/content/qbin.tgz")
            with tarfile.open(archive) as tar:
                tar.extractall(WS, filter="data")
            say(f"binary {tag}: from uploaded parts")
    os.chmod(os.path.join(dst, "midi-gen"), 0o755)
    got = tag_of(os.path.join(dst, "midi-gen.txt"))
    if got != tag:
        sys.exit(f"installed binary tag {got} != expected {tag}")
    if _drive is not None and not drive_has_bin(tag):
        for name in ("midi-gen", "midi-gen.txt"):
            dcall(f"put {name}", _drive.put, os.path.join(dst, name), f"{DRIVE_BIN}/{tag}/{name}", True)
        say(f"binary {tag}: cached to Drive")


def install_corpus(job):
    os.makedirs(CORPUS_DIR, exist_ok=True)
    if len(glob.glob(f"{CORPUS_DIR}/*.mid")) >= 400:
        say(f"corpus: already unpacked in {CORPUS_DIR}")
        return
    tgz = "/content/runescape-mids.tgz"
    if _drive is not None and drive_has_corpus():
        dcall("get corpus", _drive.get, DRIVE_CORPUS, tgz)
    if not os.path.exists(tgz):
        join_parts(f"/content/qpay-{job['batch']}-corpus_*", tgz)
        if _drive is not None and not drive_has_corpus():
            dcall("put corpus", _drive.put, tgz, DRIVE_CORPUS, True)
            say("corpus: cached to Drive")
    with tarfile.open(tgz) as tar:
        tar.extractall(CORPUS_DIR, filter="data")
    say(f"corpus ready: {len(glob.glob(f'{CORPUS_DIR}/*.mid'))} .mid files")


def latest_log_line():
    logs = [(os.path.getmtime(p), p) for p in glob.glob(os.path.join(WS, "runs", "*", "stdout.log"))]
    if not logs:
        return ""
    _, latest = max(logs)
    lines = [line for line in open(latest).read().splitlines() if line.strip()]
    return f" [{os.path.basename(os.path.dirname(latest))}] {lines[-1][:140]}" if lines else ""


def run_job(line, log):
    t0 = time.time()
    log(f"start {now()} {line}")
    env = dict(os.environ, CORPUS_DIR=CORPUS_DIR)
    proc = subprocess.Popen(["bash", "-c", line], cwd=WS, env=env)
    while True:
        try:
            rc = proc.wait(timeout=HEARTBEAT)
            break
        except subprocess.TimeoutExpired:
            say(f"  [hb {(time.time() - t0) / 60:.1f}m]{latest_log_line()}")
    log(f"{'done' if rc == 0 else f'fail rc={rc}'} {now()} ({(time.time() - t0) / 60:.1f} min) {line}")
    return rc


def host():
    r = subprocess.run(
        ["bash", "-c", "nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader"],
        capture_output=True, text=True,
    )
    gpu = r.stdout.strip().replace("\n", "; ") or "none"
    kib = next((int(line.split()[1]) for line in open("/proc/meminfo") if line.startswith("MemTotal:")), 0)
    disk = shutil.disk_usage("/content")
    return f"host: colab\ngpu: {gpu}\nram: {kib // 1024} MiB, cpus: {os.cpu_count()}, disk free: {disk.free // 2**30} GiB\nstarted: {now()}\n"


def pack_run_filter(tarinfo):
    base = os.path.basename(tarinfo.name)
    if (base.startswith("ar-model-e") or base.startswith("ar-optim-e")) and base.endswith(".bpk"):
        return None
    if base == "midi-gen":
        return None
    return tarinfo


def upload_outputs(job, out, new_runs, new_cfg, lines, host_txt):
    if _drive is None and not setup_drive():
        return None
    batch = job["batch"]
    name = os.path.basename(out)
    if dcall("put archive", _drive.put, out, f"{DRIVE_OUT}/{name}", True) is None:
        return None
    manifest = {
        "batch": batch, "tag": job["tag"], "archive": f"{DRIVE_OUT}/{name}",
        "bytes": os.path.getsize(out), "runs": new_runs, "cfg": new_cfg,
        "queue": lines, "host": host_txt, "finished": now(),
    }
    local = os.path.join(os.path.dirname(out), f"{batch}.done")
    with open(local, "w") as f:
        json.dump(manifest, f, indent=1)
    if dcall("put manifest", _drive.put, local, f"{DRIVE_OUT}/{batch}.done", True) is None:
        return None
    return f"{DRIVE_OUT}/{name}"


def upload_outputs_retrying(job, out, new_runs, new_cfg, lines, host_txt):
    deadline = time.time() + RETRY_WINDOW
    tries = 1
    while True:
        copied = upload_outputs(job, out, new_runs, new_cfg, lines, host_txt)
        if copied or time.time() + RETRY_EVERY > deadline:
            return copied
        left = (deadline - time.time()) / 60
        say(f"drive: output upload failed (try {tries}). Retry in {RETRY_EVERY}s ({left:.0f}m left)")
        waited = 0
        while waited < RETRY_EVERY:
            step = min(HEARTBEAT, RETRY_EVERY - waited)
            time.sleep(step)
            waited += step
            say(f"  [hb] waiting to retry upload ({RETRY_EVERY - waited}s)")
        tries += 1


def run(job):
    batch = job["batch"]
    if job.get("drive") and _drive is None:
        setup_drive()
    archive = join_parts(f"/content/qpay-{batch}-light_*", "/content/qlight.tgz")
    os.makedirs(WS, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(WS, filter="data")
    for path in glob.glob(os.path.join(WS, "*.sh")) + glob.glob(os.path.join(WS, "*.py")):
        os.chmod(path, 0o755)
    install_bin(job)
    install_corpus(job)
    lines = [line for line in open(os.path.join(WS, "queue.txt")).read().splitlines() if line.strip() and not line.strip().startswith("#")]
    os.makedirs(os.path.join(WS, "runs"), exist_ok=True)
    runs_before = set(os.listdir(os.path.join(WS, "runs")))
    cfg_before = set(os.listdir(os.path.join(WS, "cfg")))
    host_txt = host()
    log_path = os.path.join(WS, "qqueue.log")

    def log(msg):
        say(msg)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    log(f"batch {batch} {host_txt.splitlines()[1]} | {host_txt.splitlines()[2]}")
    global _queue_started
    _queue_started = True
    for line in lines:
        run_job(line, log)
    log(f"empty {now()}")

    new_runs = sorted(set(os.listdir(os.path.join(WS, "runs"))) - runs_before)
    new_cfg = sorted(set(os.listdir(os.path.join(WS, "cfg"))) - cfg_before)
    out = f"/content/qout-{batch}.tgz"
    with tarfile.open(out, "w:gz") as tar:
        for name in new_runs:
            with open(os.path.join(WS, "runs", name, "host.txt"), "w") as f:
                f.write(host_txt)
            tar.add(os.path.join(WS, "runs", name), arcname=f"runs/{name}", filter=pack_run_filter)
        for name in new_cfg:
            tar.add(os.path.join(WS, "cfg", name), arcname=f"cfg/{name}")
        tar.add(log_path, arcname="qqueue.log")
    say(f"packed {len(new_runs)} runs: {os.path.getsize(out) // (1024 * 1024)} MB")
    say(f"OUT_ARCHIVE={out}")
    copied = upload_outputs_retrying(job, out, new_runs, new_cfg, lines, host_txt) if job.get("drive") else None
    if copied:
        say(f"DRIVE_COPY={copied}")
    wipe_drive_credentials()
    if not job.get("unassign"):
        return
    from google.colab import runtime

    if copied:
        say("UNASSIGN: outputs on Drive, releasing VM")
    else:
        say(f"DISCARDED: outputs did not reach Drive in {RETRY_WINDOW // 60} min. UNASSIGN: releasing VM")
    runtime.unassign()


def main():
    job = json.load(open(JOB))
    if job["phase"] == "probe":
        ok = setup_drive() if job.get("drive") else False
        have_bin = tag_of(os.path.join(WS, "bin", "midi-gen.txt")) == job["tag"] or drive_has_bin(job["tag"])
        have_corpus = len(glob.glob(f"{CORPUS_DIR}/*.mid")) >= 400 or drive_has_corpus()
        if job.get("drive") and not ok:
            wipe_drive_credentials()
        say(f"DRIVE_OK={1 if ok else 0}")
        say(f"NEED_BIN={0 if have_bin else 1}")
        say(f"NEED_CORPUS={0 if have_corpus else 1}")
    elif job["phase"] == "run":
        try:
            run(job)
        except BaseException:
            wipe_drive_credentials()
            if job.get("unassign") and not _queue_started:
                say("UNASSIGN: setup failed before queue, releasing VM")
                from google.colab import runtime

                runtime.unassign()
            raise
    else:
        sys.exit(f"unknown phase {job['phase']!r}")


if __name__ == "__main__":
    main()
