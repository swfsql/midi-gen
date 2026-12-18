"""Kaggle T4x2 parallel runner for midi-gen (`rs-music-runner`)."""
import glob
import os
import queue
import shutil
import subprocess
import sys
import tarfile
import threading
import time

T0 = time.time()
LOCK = threading.Lock()
INPUT = "/kaggle/input"
OUT = "/kaggle/working"
WS = "/tmp/ws"
CORPUS_DIR = "/tmp/corpus"
EXPECTED_BATCH = None


def log(msg):
    line = f"{msg}\n"
    with LOCK:
        print(line, end="", flush=True)
        with open(os.path.join(OUT, "kqueue.log"), "a") as f:
            f.write(line)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())


def find(name, required=True):
    hits = glob.glob(f"{INPUT}/**/{name}", recursive=True)
    if not hits and required:
        tree = "\n".join(sorted(glob.glob(f"{INPUT}/*/*"))[:60])
        sys.exit(f"missing {name} under {INPUT}:\n{tree}")
    return hits[0] if hits else None


def unpack_corpus():
    os.makedirs(CORPUS_DIR, exist_ok=True)
    archive = find("runescape-mids.tgz", required=False) or find("runescape-mids.tar.gz", required=False)
    if archive:
        with tarfile.open(archive) as tar:
            tar.extractall(CORPUS_DIR)
    else:
        mid = find("runescape-garden.mid", required=True)
        shutil.copytree(os.path.dirname(mid), CORPUS_DIR, dirs_exist_ok=True)
    n_mid = len(glob.glob(f"{CORPUS_DIR}/*.mid"))
    log(f"corpus ready: {n_mid} .mid files in {CORPUS_DIR}")


def unpack_payload():
    os.makedirs(WS, exist_ok=True)
    archive = find("payload.tgz.bin", required=False) or find("payload.tar.gz", required=False)
    if archive:
        with tarfile.open(archive) as tar:
            tar.extractall(WS)
    else:
        shutil.copytree(os.path.dirname(find("kqueue.txt")), WS, dirs_exist_ok=True)
    for path in glob.glob(f"{WS}/*.sh") + glob.glob(f"{WS}/*.py") + [f"{WS}/bin/midi-gen"]:
        if os.path.exists(path):
            os.chmod(path, 0o755)


def host_info():
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True,
    ).stdout.strip().replace("\n", "; ")
    return f"host: kaggle ({os.environ.get('KAGGLE_KERNEL_RUN_TYPE', '?')})\ngpu: {gpu}\nstarted: {now()}\n"


def sync_run(run_dir, dst_dir, host_txt):
    """Copy run outputs to /kaggle/working, omitting heavy duplicate history .bpk files."""
    os.makedirs(dst_dir, exist_ok=True)
    for entry in os.listdir(run_dir):
        if (entry.startswith("ar-model-e") or entry.startswith("ar-optim-e")) and entry.endswith(".bpk"):
            continue
        if entry == "midi-gen":
            continue
        src = os.path.join(run_dir, entry)
        dst = os.path.join(dst_dir, entry)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
    with open(os.path.join(dst_dir, "host.txt"), "w") as f:
        f.write(host_txt)


def sync(before, host_txt):
    runs_root = os.path.join(WS, "runs")
    if not os.path.isdir(runs_root):
        return
    for name in sorted(set(os.listdir(runs_root)) - before):
        sync_run(os.path.join(runs_root, name), os.path.join(OUT, "runs", name), host_txt)


def main():
    os.makedirs(OUT, exist_ok=True)
    if EXPECTED_BATCH is not None and find(f"batch-{EXPECTED_BATCH}.txt", required=False) is None:
        markers = sorted(os.path.basename(p) for p in glob.glob(f"{INPUT}/**/batch-*.txt", recursive=True))
        log(f"stale payload: expected batch-{EXPECTED_BATCH}.txt, found {markers or 'no marker'}")
        sys.exit(2)

    unpack_corpus()
    unpack_payload()
    os.makedirs(os.path.join(WS, "runs"), exist_ok=True)
    budget = float(open(os.path.join(WS, "kaggle-budget.txt")).read())
    h_txt = host_info()
    with open(os.path.join(OUT, "host.txt"), "w") as f:
        f.write(h_txt)
    log(f"host {h_txt.splitlines()[1]}")

    before = set(os.listdir(os.path.join(WS, "runs")))
    jobs = queue.Queue()
    for line in open(os.path.join(WS, "kqueue.txt")).read().splitlines():
        if line.strip() and not line.startswith("#"):
            jobs.put(line)

    def lane(gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CORPUS_DIR=CORPUS_DIR)
        while True:
            try:
                line = jobs.get_nowait()
            except queue.Empty:
                return
            if time.time() - T0 > budget:
                log(f"skip {now()} gpu{gpu} (budget {budget:.0f} s) {line}")
                continue
            log(f"start {now()} gpu{gpu} {line}")
            rc = subprocess.run(["bash", "-c", line], cwd=WS, env=env).returncode
            log(f"{'done' if rc == 0 else f'fail rc={rc}'} {now()} gpu{gpu} {line}")
            with LOCK:
                sync(before, h_txt)

    n_gpus = max(1, len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()))
    lanes = [threading.Thread(target=lane, args=(gpu,)) for gpu in range(n_gpus)]
    for t in lanes:
        t.start()
    for t in lanes:
        t.join()
    log(f"empty {now()}")


if __name__ == "__main__":
    main()
