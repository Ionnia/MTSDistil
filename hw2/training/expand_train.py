"""Add official train-only samples to the pilot while keeping its calibration, dev and test fixed."""

import argparse
import json
from pathlib import Path
import tarfile
import xml.etree.ElementTree as ET

from public_data import (
    COUNTS,
    NS,
    add,
    clean,
    fetch,
    ink_image,
    main as make_pilot,
    mix,
    schools,
)

FULL = "https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz"


def expand(out, cache, n):
    if not (out / "train.jsonl").exists():
        make_pilot(out, cache)
    files = {
        s: [json.loads(l) for l in (out / (s + ".jsonl")).read_text().splitlines()]
        for s in COUNTS
    }
    formula = [r for r in files["train"] if r["group"] == "formula"]
    forbidden = {
        r["reference"] for v in files.values() for r in v if r["group"] == "formula"
    }
    old_names = {r["id"] for r in files["train"]}
    archive = cache / "mathwriting-full.tgz"
    fetch(FULL, archive)
    print("full archive fetched", archive.stat().st_size, flush=True)
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            p = Path(item.name)
            if p.suffix != ".inkml" or p.parent.name != "train":
                continue
            xml = ET.fromstring(tar.extractfile(item).read())
            a = {v.attrib["type"]: v.text for v in xml.findall(NS + "annotation")}
            label = clean(a["normalizedLabel"])
            if not 1 <= len(label) <= 96:
                continue
            label = "$" + label + "$"
            if label in forbidden:
                continue
            forbidden.add(label)
            key = "mw-" + a["sampleId"]
            formula.append(
                add(out, "train", "formula", key, key, label, ink_image(xml))
            )
            if len(formula) >= n:
                break
    if len(formula) != n:
        raise ValueError(len(formula))
    COUNTS["train"] = n
    for split, txt in schools(out, cache):
        if split != "train":
            if [r["id"] for r in txt] != [
                r["id"] for r in files[split] if r["group"] == "text"
            ]:
                raise ValueError(split)
            continue
        data = [
            *txt,
            *formula,
            *(mix(out, split, a, b) for a, b in zip(txt, formula, strict=True)),
        ]
    if not old_names.issubset(r["id"] for r in data):
        raise RuntimeError("Changed pilot sampling")
    if len({r["id"] for r in data}) != 3 * n:
        raise ValueError("Duplicate IDs")
    pages = {r["page"] for r in data if r["group"] == "text"}
    for s in ("calib", "dev", "test"):
        if pages.intersection(r["page"] for r in files[s] if r["group"] == "text"):
            raise ValueError("Page leak")
    target = out / "train.jsonl"
    target.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data))
    print("train", len(data), "school pages", len(pages), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--n", type=int, default=384)
    a = p.parse_args()
    expand(a.out, a.cache, a.n)
