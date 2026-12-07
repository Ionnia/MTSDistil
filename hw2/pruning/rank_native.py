"""Iterative activation-cosine shortlist and teacher-forced loss ablation in native F16."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "hw1/experiments"))
from run import SYSTEM


def prepare(folder, corpus):
    rows = [json.loads(s) for s in (corpus / "calib.jsonl").read_text().splitlines()]
    if any(r["split"] != "calib" for r in rows):
        raise ValueError("Expected only calibration labels")
    lines = []
    for r in rows:
        image = folder / (r["id"] + ".png")
        ref = folder / (r["id"] + ".txt")
        with Image.open(corpus / r["image"]) as src:
            rgba = ImageOps.exif_transpose(src).convert("RGBA")
            white = Image.new("RGB", rgba.size, "white")
            white.paste(rgba, mask=rgba.getchannel("A"))
            ImageOps.pad(white, (1260, 140), method=Image.Resampling.LANCZOS, color="white").save(image)
        ref.write_text(r["reference"])
        lines.append(f"{r['id']}\t{image}\t{ref}\n")
    (folder / "rows.tsv").write_text("".join(lines))
    (folder / "system.txt").write_text(SYSTEM)
    return rows


def run(folder, component, removed, mode, rows, suffix):
    prefix = folder / (component + "-" + suffix)
    out = prefix.with_suffix(".tsv")
    decoder = ROOT / ".local/models/Qwen2-VL-2B-Instruct-f16.gguf"
    vision = ROOT / ".local/models/mmproj-Qwen2-VL-2B-Instruct-f16.gguf"
    indices = ",".join(map(str, removed)) or "-"
    with prefix.with_suffix(".log").open("w") as stream:
        subprocess.run([ROOT / ".local/pruning/calibrate", decoder, vision, folder / "rows.tsv",
                        folder / "system.txt", component, indices, mode, out], stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    data = [line.split("\t") for line in out.read_text().splitlines()]
    if [row[0] for row in data] != [r["id"] for r in rows]:
        raise ValueError("Incomplete calibration results")
    values = defaultdict(list)
    for record, example in zip(data, rows):
        values[example["group"]].append([float(v) for v in record[2:]])
    # First average valid positions inside each row, then rows inside each type,
    # finally equal-weight text/formula/mixed (regardless of their token counts).
    grouped = {k: [mean(col) for col in zip(*part, strict=True)] for k, part in values.items()}
    macro = [mean(col) for col in zip(*grouped.values(), strict=True)]
    return macro, grouped


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--components", nargs="+", default=["vision","decoder"], choices=["vision","decoder"])
    args = cli.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    corpus = ROOT / ".local/hw-public"
    rows = prepare(args.work, corpus)
    for comp in args.components:
        started = time.monotonic()
        removed, rounds = [], []
        depth, count = (32,4) if comp=="vision" else (28,2)
        for i in range(count):
            macro, types = run(args.work, comp, removed, "rank", rows, f"r{i}-base")
            base, cosine = macro[0], macro[1:]
            shortlist = sorted(set(range(depth))-set(removed), key=lambda n: (cosine[n],n))[:2]
            delta, ce_types = {}, {}
            for j in shortlist:
                values, grouped = run(args.work, comp, removed+[j], "loss", rows, f"r{i}-skip{j}")
                delta[j] = values[0] - base
                ce_types[j] = {name: v[0] for name,v in grouped.items()}
            chosen = min(shortlist, key=lambda n:(delta[n],n))
            rounds.append({"already_removed": sorted(removed), "macro_cosine_distance": cosine,
                           "macro_reference_ce": base, "reference_ce_by_type": {k: v[0] for k,v in types.items()},
                           "single_skip_delta_ce": delta, "single_skip_ce_by_type": ce_types, "chosen": chosen})
            removed.append(chosen)
            report = {"component":comp, "backend":"llama.cpp b13083, Metal, F16", "groups":sorted(types),
                      "rows":len(rows), "calib_manifest_sha256":hashlib.sha256((corpus/"calib.jsonl").read_bytes()).hexdigest(),
                      "requested_depth":depth-count, "removed":sorted(removed), "rounds":rounds,
                      "elapsed_s":time.monotonic()-started}
            (args.output / f"calibrated-{comp}.json").write_text(json.dumps(report, indent=2)+"\n")
            print(comp,"round",i+1,"chosen",chosen,"mask",sorted(removed),flush=True)


if __name__ == "__main__":
    main()
