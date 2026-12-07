"""Orchestrate one time-limited private Kaggle session using the GPUs actually present."""

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path("/kaggle/working")
OUT = ROOT / "metrics"
OUT.mkdir(exist_ok=True)


def run(cmd, **kwargs):
    print("RUN", cmd, flush=True)
    return subprocess.run(cmd, check=True, **kwargs)


def launch(branch, device, epochs):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(device), "PYTHONUNBUFFERED": "1"}
    log = (OUT / (branch + ".log")).open("w", buffering=1)
    process = subprocess.Popen(
        [sys.executable, "-u", "experiment.py", branch, "--epochs", str(epochs)],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    return process, log


def wait_worker(process, log):
    last_line = ""
    while process.poll() is None:
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            lines = Path(log.name).read_text(errors="replace").splitlines()
            if lines and lines[-1] != last_line:
                last_line = lines[-1]
                print(process.args[3], last_line[-500:], flush=True)
    log.close()
    if process.returncode:
        print(Path(log.name).read_text(errors="replace")[-8000:], flush=True)
        raise RuntimeError(f"failed {process.args}")


def main():
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "transformers==4.57.3",
            "peft==0.17.1",
        ]
    )
    import torch

    gpus = torch.cuda.device_count()
    if not gpus:
        raise RuntimeError("GPU worker has no CUDA devices")
    gpuinfo = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
        text=True,
    )
    (OUT / "devices.json").write_text(
        json.dumps(
            {
                "gpu": gpuinfo,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "python": platform.python_version(),
                "timestamp": time.time(),
            }
        )
    )
    matches = sorted(Path("/kaggle/input").rglob("train.jsonl"))
    if len(matches) != 1:
        raise ValueError(f"Expected one mounted public corpus, got {matches}")
    src = matches[0].parent
    count = len(matches[0].read_text().splitlines())
    if count != 1152:
        raise ValueError(
            f"Expected the expanded train split with 1152 samples, got {count}"
        )
    os.environ.update(
        USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1"
    )
    os.environ["OCR_DATA"] = str(src)
    for f in src.glob("*.jsonl"):
        shutil.copyfile(f, OUT / ("inputs-" + f.name))
    run(
        [sys.executable, "-u", "experiment.py", "prepare"],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
    )
    branches = [("full-ce", 0), ("pruned-ce", 1 if gpus > 1 else 0), ("pruned-kd", 0)]
    workers = {}
    try:
        for branch, g in branches:
            if g in workers:
                wait_worker(*workers.pop(g))
            workers[g] = launch(branch, g, 3)
        while workers:
            _, (process, log) = workers.popitem()
            wait_worker(process, log)
    finally:
        for process, log in workers.values():
            if process.poll() is None:
                process.terminate()
                process.wait()
            log.close()
    run([sys.executable, "-u", "export_model.py"])


if __name__ == "__main__":
    main()
