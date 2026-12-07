"""Run the frozen Q8/Q8 pair on the reserved Russian images, one guarded server at a time."""
import argparse
import subprocess
import sys
from pathlib import Path

from prepare import DATA, HERE, MANIFEST, ROOT, check_split, lines, require, sha

sys.path.insert(0, str(HERE.parent / "session"))
from measure import TRAINED, read, run_block

BASE, CE = "base-225-on", "ce-225-on"
BLOCKS = {"first": [BASE, CE], "second": [CE, BASE]}
DIGEST = "7cfa1d553c3b4563522aaf51039bafa3ced475e7e7ac2288db75b13d17bbff1d"


def design():
    require(sha(MANIFEST) == DIGEST, MANIFEST)
    rows = lines(MANIFEST)
    check_split(rows)
    original = read(TRAINED / "test/manifest.json")
    selection = read(TRAINED / "selection.json")
    require(selection["selected"] == "ce-q8" and
            read(HERE.parent / "session/selection.json")["selected"] == "225-on", "selection")
    base = {k: v for k, v in original["models"].items() if k.endswith("-Q8_0.gguf")}
    models = {BASE: base, CE: selection["models"]}
    require(all(len(weights) == 2 for weights in models.values()) and
            all(original["models"][k] == v for k, v in models[CE].items()), "models")
    manifest = {key: original[key] for key in ("prompt", "runtime_sha256")}
    manifest["samples"] = {r["id"]: dict(reference=r["reference"], group="text") for r in rows}
    pages = {r["id"]: r["page"] for r in rows}
    images = {block: list(pages)[i::2] for i, block in enumerate(BLOCKS)}
    return rows, manifest, pages, images, models


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = cli.parse_args()
    rows, manifest, pages, images, models = design()
    if args.worker:
        from mac_guard import snapshot
        block, config = args.worker
        folder = args.out / block / config
        require((folder / "memory.jsonl").is_file() and snapshot()["swapout_pages"] == 0, "preflight")
        data = {}
        for r in rows:
            path = DATA / r["image"]
            require(sha(path) == r["sha256"], path)
            data[r["id"]] = (path, r["id"], "text", r["reference"])
        return run_block(folder, "russian", block, config, manifest, images[block],
                         data, pages, models[config])
    for block, configs in BLOCKS.items():
        for config in configs:
            folder = args.out / block / config
            if (folder / "run.json").exists():
                continue
            print(folder, flush=True)
            folder.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, ROOT / "hw2/mac_guard.py", folder / "memory.jsonl",
                            sys.executable, __file__, "--out", args.out, "--worker", block, config],
                           check=True)


if __name__ == "__main__":
    main()
