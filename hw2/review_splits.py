"""Offline checks on the public OCR corpus and page sensitivity of Q4/Q8."""
import argparse
from collections import Counter
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path
import unicodedata

HW = Path(__file__).resolve().parent


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def signature(text):
    return "".join(unicodedata.normalize("NFC", text).split())


def check_splits(public_dir=None):
    properties = {}
    for split, counts in [
        ("train-expanded", (384, 384, 384)), ("calib", (6, 6, 6)),
        ("dev", (24, 24, 24)), ("test", (24, 24, 0)),
    ]:
        manifest = HW / "training/results" / (split + ".jsonl")
        rows = jsonl(manifest)
        if public_dir is not None:
            actual = public_dir / ("train.jsonl" if split == "train-expanded" else manifest.name)
            if actual.read_bytes() != manifest.read_bytes():
                raise ValueError(f"Manifest differs: {actual}")
            for row in rows:
                image = public_dir / row["image"]
                if hashlib.sha256(image.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError(f"Image differs: {image}")
            print(f"{split}: verified manifest and {len(rows)} PNG hashes")
        by_id = {r["id"]: r for r in rows}
        groups = Counter(r["group"] for r in rows)
        assert tuple(groups[g] for g in ("text", "formula", "mixed")) == counts
        assert len(rows) == len(by_id) == len({r["sha256"] for r in rows})
        for r in rows:
            if r["group"] == "mixed":
                assert r["synthetic"]
                assert [by_id[i]["group"] for i in r["component_ids"]] == ["text", "formula"]
        properties[split] = {
            "id": set(by_id),
            "sha256": {r["sha256"] for r in rows},
            "school page": {r["page"].casefold() for r in rows if r["group"] == "text"},
            "formula": {signature(r["reference"]) for r in rows if r["group"] == "formula"},
            "text": {signature(r["reference"]).casefold() for r in rows if r["group"] == "text"},
        }
        print(f"{split}: {len(rows)} rows, {len(properties[split]['school page'])} school pages")
    for left, right in combinations(properties, 2):
        for key in properties[left]:
            overlap = properties[left][key] & properties[right][key]
            if overlap:
                raise ValueError((left, right, key, len(overlap)))


def text_influence():
    folder = HW / "precision/dev"
    pages = json.loads((folder / "page_index.json").read_text())
    dev = HW / "training/results/dev.jsonl"
    manifest = json.loads((folder / "manifest.json").read_text())
    assert hashlib.sha256(dev.read_bytes()).hexdigest() == manifest["public_dev_sha256"]
    with gzip.open(folder / "formatted.jsonl.gz", "rt") as stream:
        formatted = {(r["config"], r["image"]): r["markdown"] for r in map(json.loads, stream)}
    errors = Counter()
    chars = Counter()
    for block in ("first", "second"):
        source = folder / block
        control = jsonl(source / "q8/predictions.jsonl")
        compact = jsonl(source / "q4-q8/predictions.jsonl")
        for a, b in zip(control, compact, strict=True):
            assert (a["image"], a["reference"], a["group"]) == (b["image"], b["reference"], b["group"])
            if a["group"] != "text":
                continue
            for row in (a, b):
                assert formatted[row["config"], row["image"]] == unicodedata.normalize("NFC", row["prediction"].strip())
            page = pages[a["image"]]
            errors[page] += b["edits"] - a["edits"]
            chars[page] += a["characters"]
    total = sum(errors.values())
    n = sum(chars.values())
    print(f"Paired text CER difference: {total}/{n} = {100 * total / n:+.2f} pp")
    for page in sorted(errors):
        print(f"Without {page}: {100 * (total - errors[page]) / (n - chars[page]):+.2f} pp")


def selected_test_influence():
    """Check sensitivity of both text criteria using paired held-out school pages."""
    trained = HW / "precision/trained"
    chosen = json.loads((trained / "selection.json").read_text())["selected"]
    control = chosen.split("-")[0] + "-f16"
    measured = json.loads((trained / "test/summary.json").read_text())["measurements"]
    sample = measured[chosen]["page_quality"]
    reference = measured[control]["page_quality"]
    counts = {}
    for page, groups in sample.items():
        if "text" not in groups:
            continue
        a, b = groups["text"], reference[page]["text"]
        if (a["n"], a["chars"]) != (b["n"], b["chars"]):
            raise ValueError(f"Different test inputs for {page}")
        counts[page] = Counter(n=a["chars"], errors=a["edits"], control=b["edits"])
    total = sum(counts.values(), Counter())
    print(f"{chosen} test, {len(counts)} pages, edits {total['errors']}/{total['n']}, "
          f"at most {15 * total['n'] // 100} for CER <= 15%")
    for page, values in sorted(counts.items()):
        subset = total - values
        cer = 100 * subset["errors"] / subset["n"]
        delta = 100 * (subset["errors"] - subset["control"]) / subset["n"]
        print(f"Without {page}: CER {cer:.2f}%, vs {control} {delta:+.2f} pp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-dir", type=Path, help="Also verify local expanded manifests and PNGs")
    check_splits(parser.parse_args().public_dir)
    text_influence()
    selected_test_influence()
