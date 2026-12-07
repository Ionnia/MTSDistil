"""Stage only the allowlisted public-data / training code as a private Kaggle script."""

import argparse
import base64
import json
from pathlib import Path
import zlib

HERE = Path(__file__).resolve().parent
STEM = "mtsdistil-ocr-"


def bundle(stage, owner, path, date):
    slug = STEM + stage + "-" + date
    files = {
        "data": ["public_data.py"],
        "datafull": ["public_data.py", "expand_train.py"],
        "pilot": ["pilot.py"],
        "probe-base": ["fingerprint_export.py", "../pruning/hf_layers.py"],
        "probe-full": [
            "fingerprint_export.py",
            "../pruning/hf_layers.py",
            "../../hw3/replay.py",
            "experiment.py",
            "export_model.py",
        ],
        "probe-trained": ["fingerprint_export.py", "../pruning/hf_layers.py"],
        "cal": [
            "../../hw3/replay.py",
            "experiment.py",
            "../pruning/hf_layers.py",
            "run_calibration.py",
        ],
        "learn": [
            "../pruning/evidence/calibrated-vision.json",
            "../../hw3/replay.py",
            "experiment.py",
            "../pruning/hf_layers.py",
            "run_cloud.py",
            "export_model.py",
            "public_data.py",
        ],
    }[stage]
    code = 'import base64, os, subprocess, sys, zlib\nfrom pathlib import Path\np=Path("/kaggle/temp/ocr-code");p.mkdir(exist_ok=True,parents=True)\n'
    for rel in files:
        src = HERE / rel
        packed = base64.b64encode(zlib.compress(src.read_bytes())).decode()
        code += f"(p / {src.name!r}).write_bytes(zlib.decompress(base64.b64decode({packed!r})))\n"
    if stage == "data":
        cmd = "['public_data.py','--out','/kaggle/working/public','--cache','/kaggle/temp/public-sources']"
    elif stage == "datafull":
        cmd = "['expand_train.py','--out','/kaggle/working/public','--cache','/kaggle/temp/public-sources']"
    elif stage.startswith("probe-"):
        cmd = str(["fingerprint_export.py", stage.removeprefix("probe-")])
    elif stage == "cal":
        cmd = "['run_calibration.py']"
    elif stage == "pilot":
        cmd = "['pilot.py']"
    else:
        cmd = "['run_cloud.py']"
    code += f"subprocess.run([sys.executable]+{cmd},cwd=p,check=True)\n"
    path.mkdir(parents=True, exist_ok=True)
    (path / "run.py").write_text(code)
    dependencies = {
        "learn": ["datafull"],
        "cal": ["data"],
        "probe-base": ["data"],
        "probe-trained": ["data", "learn"],
        "probe-full": ["data", "learn"],
    }.get(stage, [])
    meta = dict(
        id=owner + "/" + slug,
        title=slug,
        code_file="run.py",
        language="python",
        kernel_type="script",
        is_private=True,
        enable_gpu=stage not in ("data", "datafull"),
        enable_internet=True,
        dataset_sources=[],
        kernel_sources=[
            owner + "/" + STEM + source + "-" + date for source in dependencies
        ],
        competition_sources=[],
    )
    (path / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage",
        choices=[
            "data",
            "datafull",
            "pilot",
            "cal",
            "learn",
            "probe-base",
            "probe-trained",
            "probe-full",
        ],
    )
    p.add_argument("--owner", required=True)
    p.add_argument("--date", required=True)
    p.add_argument("--staging", type=Path, required=True)
    a = p.parse_args()
    bundle(a.stage, a.owner, a.staging, a.date)
