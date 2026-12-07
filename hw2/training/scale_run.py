"""Start independent T4 replicas sharing one optimizer trajectory. Preserve failed runs."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

from scale_policy import BRANCH, WARM, sha

INPUT = Path("/kaggle/input")
DATA = Path("/kaggle/temp/public")
OUT = Path("/kaggle/working/metrics")
OUT.mkdir(exist_ok=True)


def main():
    started = time.time()
    os.environ.update(
        USE_TF="0",
        USE_FLAX="0",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        GLOO_SOCKET_IFNAME="lo",
    )
    (archive,) = INPUT.rglob("public.zip")
    provenance = json.loads((archive.parent / "provenance.json").read_text())
    if sha(archive) != provenance["archive_sha256"]:
        raise ValueError("archive SHA")
    with zipfile.ZipFile(archive) as z:
        z.extractall(DATA)
    for name, digest in provenance["manifests"].items():
        if sha(DATA / name) != digest:
            raise ValueError(name)
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2))
    (warm,) = (
        p.parent
        for p in INPUT.rglob("adapter_model.safetensors")
        if p.parent.parts[-2:] == ("full-ce", "adapter-epoch3")
    )
    for name, digest in WARM.items():
        if sha(warm / name) != digest:
            raise ValueError(name)
    os.environ["OCR_WARM"] = str(warm)
    resumes = list(INPUT.rglob("resume.pt"))
    if resumes:
        (resume,) = resumes
        if json.loads((resume.parent / "provenance.json").read_text()) != provenance:
            raise ValueError("Different data")
        shutil.copytree(resume.parent / BRANCH, OUT / BRANCH)
        shutil.copyfile(resume, OUT / "resume.pt")
    print("VERIFIED", provenance["archive_sha256"], warm, resumes, flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "transformers==4.57.3",
            "peft==0.17.1",
        ],
        check=True,
    )
    devices = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).splitlines()
    n = min(2, len(devices))
    if not n:
        raise RuntimeError("No GPU")
    print("DEVICES", devices, flush=True)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node",
            str(n),
            "scale_train.py",
        ]
    )
    status = dict(
        devices=devices,
        start=started,
        end=time.time(),
        exit_code=result.returncode,
        resumable=(OUT / "resume.pt").is_file(),
    )
    (OUT / "status.json").write_text(json.dumps(status, indent=2))
    print("WORKER STATUS", status, flush=True)
    if result.returncode and not status["resumable"]:
        raise RuntimeError("Worker failed before the first checkpoint")


if __name__ == "__main__":
    main()
