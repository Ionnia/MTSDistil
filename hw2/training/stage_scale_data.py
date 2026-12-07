"""Stage the public corpus builder as a private CPU-only script."""

import argparse
import base64
import json
from pathlib import Path
import zlib

HERE = Path(__file__).resolve().parent


def stage(directory, owner, stamp, parent):
    slug = "mtsdistil-ocr-data12k-" + stamp
    files = [
        "public_data.py",
        "expand_train.py",
        "scale_data.py",
        "../../hw3/check_school_pool.py",
        "../../hw3/russian/inputs.jsonl",
    ]
    code = """import base64, subprocess, sys, zlib
from pathlib import Path
p = Path('/kaggle/temp/ocr-code')
p.mkdir(parents=True, exist_ok=True)
"""
    for name in files:
        source = HERE / name
        data = base64.b64encode(zlib.compress(source.read_bytes())).decode()
        code += f"(p/{source.name!r}).write_bytes(zlib.decompress(base64.b64decode({data!r})))\n"
    code += "subprocess.run([sys.executable,'-u','scale_data.py'],cwd=p,check=True)\n"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "run.py").write_text(code)
    (directory / "kernel-metadata.json").write_text(
        json.dumps(
            dict(
                id=owner + "/" + slug,
                title=slug,
                code_file="run.py",
                language="python",
                kernel_type="script",
                is_private=True,
                enable_gpu=False,
                enable_internet=True,
                dataset_sources=[],
                kernel_sources=[owner + "/mtsdistil-ocr-datafull-" + parent],
                competition_sources=[],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--staging", type=Path, required=True)
    cli.add_argument("--owner", required=True)
    cli.add_argument("--date", required=True)
    cli.add_argument("--parent", required=True)
    args = cli.parse_args()
    stage(args.staging, args.owner, args.date, args.parent)
