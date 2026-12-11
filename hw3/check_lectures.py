"""Recompute the lecture note from the original 1152-example experiment. No model needed."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from replay import distance, normalize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAINING = ROOT / "hw2/training/results"
GROUPS = ("text", "formula", "mixed")


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def predictions(branch):
    rows = records(TRAINING / f"learning/{branch}/dev-epoch3.jsonl")
    result = {r["id"]: r for r in rows}
    if len(rows) != 72 or len(result) != len(rows):
        raise ValueError(branch)
    for r in rows:
        if distance(normalize(r["reference"]), r["formatted_prediction"]) != r["edits"]:
            raise ValueError(r["id"])
    return result


def compare():
    branches = ("pruned-ce", "pruned-kd", "full-ce")
    runs = [predictions(b) for b in branches]
    base = runs[0]
    for run in runs[1:]:
        if set(run) != set(base) or any(run[k][f] != base[k][f] for k in base
                                        for f in ("group", "reference", "sha256")):
            raise ValueError("dev alignment")
    print("HF after 216 steps:", *branches)
    for group in GROUPS:
        keys = [k for k, r in base.items() if r["group"] == group]
        print(group, "edits", [sum(run[k]["edits"] for k in keys) for run in runs])
        if group == "formula":
            exact = [{k for k in keys if run[k]["edits"] == 0} for run in runs]
            for branch, hits in zip(branches, exact):
                print(branch, len(hits), "gained/lost vs pruned-ce", len(hits-exact[0]), len(exact[0]-hits))


def profile():
    def stamp(line):
        minutes, seconds, ms, us = map(int, line.split()[0].split("."))
        return 60000*minutes + 1000*seconds + ms + us/1000

    for budget in (225, 128):
        spans, other = [], []
        for block in ("first", "second"):
            folder = HERE / f"session/dev/{block}/{budget}-on"
            with gzip.open(folder / "server.log.gz", "rt") as log:
                chunks = log.read().split("processing task, is_child = 0")[2:]
            for r, chunk in zip(records(folder / "predictions.jsonl"), chunks, strict=True):
                if not r["cache_prompt"]:
                    continue
                start, end = [stamp(line) for line in chunk.splitlines()
                              if "encoding mtmd batch" in line or "decoding image batch" in line]
                prefill = float(re.search(r"prompt eval time =\s*([\d.]+) ms", chunk)[1])
                spans.append(end-start)
                other.append(prefill-(end-start))
        print(budget, len(spans), "cached requests, median mtmd span / remaining prefill (ms)",
              round(median(spans), 2), round(median(other), 2))


def padding():
    from PIL import Image

    data = ROOT / ".local/hw-public-expanded"
    counts = {g: [] for g in GROUPS}
    for row in records(TRAINING / "train-expanded.jsonl"):
        path = data / row["image"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(path)
        with Image.open(path) as image:
            w, h = image.size
        # ImageOps.pad centers the resized rectangle and uses round-to-even.
        width, height = (1260, round(h/w*1260)) if w > 9*h else (round(w/h*140), 140)
        x, y = round((1260-width)/2), round((140-height)/2)
        outside = sum(i+28 <= x or x+width <= i or j+28 <= y or y+height <= j
                      for i in range(0, 1260, 28) for j in range(0, 140, 28))
        counts[row["group"]].append(outside)
    for group, values in counts.items():
        print(group, "outside / all", sum(values), 225*len(values),
              f"{100*sum(values)/(225*len(values)):.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", action="store_true")
    args = parser.parse_args()
    compare()
    profile()
    if args.images:
        padding()
