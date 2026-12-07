"""Pack only the full-depth training, export and scoring code for a private T4 run."""

import argparse
import base64
import json
from pathlib import Path
import zlib

HERE = Path(__file__).resolve().parent
STEM = "mtsdistil-ocr-"


def stage(directory, owner, stamp, data, parent, resume=None):
    slug = STEM + "scale12k-" + stamp
    files = [
        "experiment.py",
        "export_model.py",
        "fingerprint_export.py",
        "../pruning/hf_layers.py",
        "../../hw3/replay.py",
        "scale_train.py",
        "scale_run.py",
        "scale_policy.py",
    ]
    code = """import base64, subprocess, sys, zlib
from pathlib import Path
p = Path('/kaggle/temp/ocr-code')
p.mkdir(parents=True, exist_ok=True)
"""
    for name in files:
        source = HERE / name
        data64 = base64.b64encode(zlib.compress(source.read_bytes())).decode()
        code += f"(p/{source.name!r}).write_bytes(zlib.decompress(base64.b64decode({data64!r})))\n"
    code += "subprocess.run([sys.executable,'-u','scale_run.py'],cwd=p,check=True)\n"
    dependencies = ["data12k-" + data, "learn-" + parent]
    if resume:
        dependencies.append("scale12k-" + resume)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "run.py").write_text(code)
    meta = dict(
        id=owner + "/" + slug,
        title=slug,
        code_file="run.py",
        language="python",
        kernel_type="script",
        is_private=True,
        enable_gpu=True,
        enable_internet=True,
        dataset_sources=[],
        competition_sources=[],
        kernel_sources=[owner + "/" + STEM + source for source in dependencies],
    )
    (directory / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--staging", type=Path, required=True)
    cli.add_argument("--owner", required=True)
    cli.add_argument("--date", required=True)
    cli.add_argument("--data", required=True)
    cli.add_argument("--parent", required=True)
    cli.add_argument("--resume")
    args = cli.parse_args()
    stage(args.staging, args.owner, args.date, args.data, args.parent, args.resume)
