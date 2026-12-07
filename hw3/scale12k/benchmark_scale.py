"""Apply frozen 225-on sessions to selected checkpoints only, reusing tracked controls."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / n) for n in ("session", "russian")]
from measure import TRAINED, SOURCE, design, file_hash, load_data, read, run_block
from report import lines, require
import paired
from prepare import DATA as SCHOOL

SCALE = ROOT / "hw2/training/results/scale12k"
EXTRA = SCALE / "test-extra.jsonl"
PUBLIC = ROOT / ".local/hw-public-12k"
EVIDENCE = ROOT / "hw2/pruning/evidence/trained-scale12k"
F16, Q8 = "scale-f16-225-on", "scale-q8-225-on"
CE = "ce-225-on"
SPLITS = ("dev", "test", "retro", "russian", "test-extra")
BLOCKS = ("first", "second")


def plan(split):
    """Assemble labels, page IDs, block order and image hashes from the committed splits."""
    if split in SOURCE:
        manifest, blocks = design(split, "225-on")
        pages = (read(TRAINED / SOURCE[split] / "page_index.json") if split != "retro" else
                 {k: Path(k).stem.rsplit("-", 1)[0] for k in manifest["samples"]})
        return manifest, pages, {k: blocks[k]["images"] for k in BLOCKS}
    if split == "russian":
        rows, manifest, pages, images, _ = paired.design()
    else:
        require(split == "test-extra" and file_hash(EXTRA) == (HERE / "test-extra.sha256").read_text().strip(), split)
        rows = lines(EXTRA)
        require(len(rows) == len({r["id"] for r in rows}) == len({r["sha256"] for r in rows}) == 256
                and all(r["group"] == "formula" and r["split"] == split and r["id"] == r["page"]
                        for r in rows), EXTRA)
        original = read(TRAINED / "test/manifest.json")
        manifest = {k: original[k] for k in ("prompt", "runtime_sha256")}
        pages = {r["id"]: r["page"] for r in rows}
        images = {block: list(pages)[i::2] for i, block in enumerate(BLOCKS)}
    manifest["samples"] = {r["id"]: dict(group=r.get("group", "text"), reference=r["reference"],
                                        image_sha256=r["sha256"]) for r in rows}
    return manifest, pages, images


def inputs(split, manifest):
    if split == "russian":
        data = {r["id"]: (SCHOOL / r["image"], r["id"], "text", r["reference"])
                for r in lines(paired.MANIFEST)}
    else:
        base = PUBLIC if split == "test-extra" else ROOT / ".local/hw-public-expanded"
        path = base / (split + ".jsonl") if split != "retro" else None
        if path:
            digest = file_hash(EXTRA) if split == "test-extra" else manifest[f"public_{split}_sha256"]
            require(file_hash(path) == digest, path)
        data = load_data(path, split)
    require(data.keys() == manifest["samples"].keys(), split)
    for key, (path, _, group, ref) in data.items():
        s = manifest["samples"][key]
        require((file_hash(path), group, ref) == (s["image_sha256"], s["group"], s["reference"]), key)
    return data


def configs(split):
    return [F16, Q8] if split == "dev" else [CE if split in ("russian", "test-extra") else "225-on", Q8]


def location(out, split, block, name):
    if name == "225-on":
        return HERE.parent / "session" / split / block / name
    if name == CE and split == "russian":
        return HERE.parent / "russian/evidence" / block / name
    return out / split / block / name


def models(name):
    selected = read(TRAINED / "selection.json")
    require(selected["selected"] == "ce-q8" and
            read(HERE.parent / "session/selection.json")["selected"] == "225-on", "selection")
    if name in (CE, "225-on"):
        return selected["models"]
    require(name in (Q8, F16), name)
    files = read(EVIDENCE / "trained-Q8_0.json")["files"]
    suffix = "-f16-trained-scale12k.gguf" if name == F16 else "-Q8_0-trained-scale12k.gguf"
    pair = {k: dict(bytes=v["total_bytes"], sha256=v["sha256"]) for k, v in files.items()
            if k.endswith(suffix)}
    require(len(pair) == 2 and not pair.keys() & selected["models"].keys(), name)
    return pair


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["control", "dev", "test"])
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.phase == "control":
        splits = ["test-extra"]
    else:
        if not args.worker:
            subprocess.run(["python3", ROOT / "hw2/pruning/trained_export.py", "audit", EVIDENCE,
                            "--scale12k"], check=True)
        splits = ["dev"] if args.phase == "dev" else SPLITS[1:]
    for split in splits:
        manifest, pages, images = plan(split)
        for block in BLOCKS:
            order = configs(split) if block == "first" else configs(split)[::-1]
            for name in order:
                if name not in ((CE,) if args.phase == "control" else (F16, Q8)):
                    continue
                folder = location(args.out, split, block, name)
                if args.worker:
                    if [split, block, name] != args.worker:
                        continue
                    from mac_guard import snapshot
                    require((folder / "memory.jsonl").is_file() and snapshot()["swapout_pages"] == 0, "preflight")
                    return run_block(folder, split, block, name, manifest, images[block],
                                     inputs(split, manifest), pages, models(name))
                if (folder / "run.json").exists():
                    continue
                print(folder, flush=True)
                folder.mkdir(exist_ok=True, parents=True)
                subprocess.run([sys.executable, ROOT / "hw2/mac_guard.py", folder / "memory.jsonl",
                                sys.executable, __file__, args.phase, "--out", args.out, "--worker",
                                split, block, name], check=True)
    require(args.worker is None, args.worker)


if __name__ == "__main__":
    main()
