"""Run component ablations against the frozen handwriting manifest or public dev."""
import argparse
import gzip
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import PIL

from benchmark import ocr, write_json
from quantize import ROOT, MODELS, file_hash

BASE = ROOT / "hw2/measurements"
LLM = "Qwen2-VL-2B-Instruct"
VISION = "mmproj-" + LLM
PAIRS = {"fp16": ("f16", "f16"), "q8": ("Q8_0", "Q8_0"),
         "q8-f16": ("Q8_0", "f16"), "f16-q8": ("f16", "Q8_0"),
         "q4-f16": ("Q4_K_M", "f16"), "q4-q8": ("Q4_K_M", "Q8_0"),
         "q5-q8": ("Q5_K_M", "Q8_0")}
MIXED = ["q8-f16", "f16-q8", "q4-f16", "q4-q8"]


def inventory(configs):
    items = {}
    for component, index in [(LLM, 0), (VISION, 1)]:
        for precision in sorted({PAIRS[c][index] for c in configs}):
            path = MODELS / f"{component}-{precision}.gguf"
            if path.is_file():
                items[path.name] = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
    return items


def load_data(public_path, split="dev"):
    if public_path:
        rows = [json.loads(line) for line in public_path.read_text().splitlines()]
        if any(r["split"] != split or file_hash(public_path.parent / r["image"]) != r["sha256"] for r in rows):
            raise ValueError("Public split or image hash mismatch")
        samples = [(public_path.parent / r["image"], r["id"], r["group"], r["reference"]) for r in rows]
    else:
        samples = ocr.load_samples(ROOT / "data/lines")
    by_id = {r[1]: r for r in samples}
    if len(by_id) != len(samples) or any(not r[3] or not r[0].is_file() for r in samples):
        raise ValueError("Duplicate identifiers, missing images or references")
    return by_id


def prepare(out, public_path, configs, control_only, split):
    base = json.loads((BASE / "manifest.json").read_text())
    by_id = load_data(public_path, split)
    if public_path:
        # Alternate examples within each class, then reverse model order in block two.
        parts = [[], []]
        for group in sorted({r[2] for r in by_id.values()}):
            ids = [r[1] for r in by_id.values() if r[2] == group]
            for i in range(2):
                parts[i].extend(ids[i::2])
        blocks = {"first": {"images": parts[0], "configs": configs},
                  "second": {"images": parts[1], "configs": list(reversed(configs))}}
    else:
        variants = configs or MIXED
        blocks = {name: {"images": value["images"], "configs": cfg} for (name, value), cfg in
                  zip(base["blocks"].items(), [variants, list(reversed(variants)),
                      list(reversed(variants)) + (["q8", "fp16"] if not configs else [])], strict=True)}
    if control_only:
        blocks = {"first": {"images": base["blocks"]["repeat"]["images"], "configs": configs}}
    used = {"fp16", "q8", *(c for block in blocks.values() for c in block["configs"])}
    sources = {key: {"image_sha256": file_hash(r[0]), "reference": r[3], "group": r[2]}
               for key, r in by_id.items()}
    runtime = file_hash(ocr.BINARY)
    if base["runtime_sha256"] != runtime or ocr.SYSTEM != base["prompt"]:
        raise ValueError("Incompatible runtime or prompt")
    if not public_path and (set(sources) != set(base["samples"]) or any(
            src["image_sha256"] != base["samples"][key]["image_sha256"] or
            file_hash(by_id[key][0].with_suffix(".md")) != base["samples"][key]["reference_sha256"]
            for key, src in sources.items())):
        raise ValueError("Input drift relative to published handwriting data")
    if control_only:
        sources = {k: sources[k] for k in blocks["first"]["images"]}
    manifest = {"runtime": ocr.BUILD, "runtime_sha256": runtime, "prompt": ocr.SYSTEM,
                "macOS": platform.mac_ver()[0], "chip": subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                "python": platform.python_version(), "pillow": PIL.__version__, "max_tokens": 128,
                "seed": 42, "pairs": PAIRS, "image_tokens": 225,
                "base_manifest_sha256": file_hash(BASE / "manifest.json"), "models": inventory(used),
                "public_dev_sha256": file_hash(public_path) if public_path and split == "dev" else None,
                "blocks": blocks, "samples": sources}
    if split == "test":
        manifest["public_test_sha256"] = file_hash(public_path)
    for stem, q in base["quantization"]["files"].items():
        for kind, field in [("f16", "source_sha256"), ("Q8_0", "output_sha256")]:
            if manifest["models"][f"{stem}-{kind}.gguf"]["sha256"] != q[field]:
                raise ValueError("F16/Q8 hash mismatch")
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("Cannot resume with different inputs")
    else:
        write_json(path, manifest)
    if public_path:
        public = [json.loads(l) for l in public_path.read_text().splitlines()]
        pages = {r["id"]: r["page"] for r in public}
        write_json(out / "page_index.json", pages)
    return blocks


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    public = cli.add_mutually_exclusive_group()
    public.add_argument("--dev", type=Path)
    public.add_argument("--test", type=Path, help="Evaluate the frozen candidates on the public test split")
    cli.add_argument("--control-only", action="store_true", help="Run only the 18 existing technical controls")
    cli.add_argument("--configs", nargs="+")
    cli.add_argument("--extra-pairs", type=Path, help="JSON map from variant to two GGUF filename suffixes")
    cli.add_argument("--worker", nargs=2, metavar=("BLOCK", "CONFIG"), help=argparse.SUPPRESS)
    args = cli.parse_args()
    public_path = args.test or args.dev
    split = "test" if args.test else "dev"
    if args.test and not args.configs and not args.worker:
        cli.error("--test requires the explicit list of already selected configurations")
    if args.control_only and (not args.configs or public_path):
        cli.error("--control-only requires configs and the handwriting dataset")
    if args.extra_pairs:
        extra = json.loads(args.extra_pairs.read_text())
        if any(c in PAIRS or not isinstance(pair, list) or len(pair) != 2
               or any(not isinstance(v, str) or "/" in v or not v for v in pair)
               for c, pair in extra.items()):
            cli.error("invalid or overlapping --extra-pairs")
        PAIRS.update(extra)
    if args.configs and not set(args.configs) <= PAIRS.keys():
        cli.error("unknown configuration")
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if args.worker:
        block, config = args.worker
        manifest = json.loads((out / "manifest.json").read_text())
        by_id = load_data(public_path, split)
        selected = [by_id[key] for key in manifest["blocks"][block]["images"]]
        language, vision = PAIRS[config]
        ocr.CONFIGS[config] = (language, vision, ocr.LARGE, False)
        ocr.MODELS = MODELS
        folder = out / block / config
        warm = ROOT / ".local/smoke"
        ocr.make_smoke(warm)
        with (folder / "predictions.jsonl").open("w") as stream:
            result = ocr.benchmark(config, selected, folder, stream, 1, 128, warm / "text/sample.png")
        log = folder / f"{config}.log"
        with log.open("rb") as raw, gzip.open(log.with_suffix(".log.gz"), "wb") as compressed:
            shutil.copyfileobj(raw, compressed)
        log.unlink()
        write_json(folder / f"{config}.json", result)
        return
    configs = args.configs or (["fp16", "q8", *MIXED] if public_path else None)
    for block, design in prepare(out, public_path, configs, args.control_only, split).items():
        for config in design["configs"]:
            folder = out / block / config
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / f"{config}.json").is_file():
                continue
            attempts = len(list(folder.glob("memory-*.jsonl")))
            cmd = [sys.executable, Path(__file__).with_name("mac_guard.py"), folder / f"memory-{attempts}.jsonl",
                   sys.executable, __file__, "--out", out, "--worker", block, config]
            if args.extra_pairs:
                cmd.extend(["--extra-pairs", args.extra_pairs])
            if public_path:
                cmd.extend(["--" + split, public_path])
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
