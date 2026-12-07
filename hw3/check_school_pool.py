"""Audit School Notebooks RU annotations without loading any images or models."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "hw2/training/results"
# The serialized order and separators below belong to this exact COCO export.
SHA256 = {
    "test": "5f79f099af410328ce563a424faac3c69170fcd42f89d9d0c65f02a3ffc46018",
    "val": "58906cc9cdad2514597a20ec9dfb2ff9663f14e65f67f7c2af6b8706ccd398e7",
    "train": "9436135b4fed7ee05e04d4ae32b9edfb46dd75fae7d022726ac23d1bf42aeee6",
}


def annotations(stream):
    # A single line in the train JSON contains 147 MiB. Decode objects in chunks.
    chunk = 1 << 20
    header, buf = stream.read(chunk).split('"annotations": [', 1)
    images = json.loads(header + '"annotations": []}')["images"]
    yield {r["id"]: "ru-" + r["file_name"] for r in images}
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        if len(buf) - pos < 65536:
            buf = buf[pos:] + stream.read(chunk)
            pos = 0
        if buf[pos] == "]":
            return
        if buf[pos] == ",":
            pos += 2
        row, pos = decoder.raw_decode(buf, pos)
        if row["category_id"] == 0 and "group_id" in row:
            yield row


def eligible(stream):
    records = annotations(stream)
    pages = next(records)
    groups = defaultdict(lambda: defaultdict(list))
    for row in records:
        words = groups[row["image_id"]][row["group_id"]]
        attrs = row["attributes"]
        text = unicodedata.normalize("NFC", " ".join((attrs.get("translation") or "").split()))
        if text in ("", "*", "###") or attrs.get("occluded") or "$" in text or "??" in text:
            words.append(None)
            continue
        points = row["segmentation"][0]
        x, y = points[::2], points[1::2]
        words.append((min(x), text, min(y), max(x), max(y)))
    order = sorted(groups)
    random.Random(42).shuffle(order)
    candidates = defaultdict(list)
    for page in order:
        for group, words in sorted(groups[page].items()):
            if not 2 <= len(words) <= 12 or None in words:
                continue
            left, labels, top, right, bottom = zip(*sorted(words))
            line = " ".join(labels)
            ratio = (max(right) - min(left)) / max(max(bottom) - min(top), 1)
            if 3 < ratio < 22 and len(line) <= 95 and re.search("[а-яА-ЯёЁ]", line):
                candidates[pages[page]].append((pages[page], group, line))
    return set(pages.values()), candidates


def audit(cache):
    selected = {}
    for split in ("test", "dev", "calib", "train-expanded"):
        rows = [json.loads(s) for s in (RESULTS / f"{split}.jsonl").read_text().splitlines()]
        text = [r for r in rows if r["group"] == "text"]
        mixed = [r["component_ids"][0] for r in rows if r["group"] == "mixed"]
        if mixed != ([] if split == "test" else [r["id"] for r in text]):
            raise ValueError(f"Unexpected synthetic text components in {split}")
        selected[split] = [(r["page"], r["polygon_group"], r["reference"]) for r in text]
        print(split, "text", len(text), "distinct labels", len({r["reference"] for r in text}),
              "pages", len({r["page"] for r in text}), "reused in mixed", len(mixed))

    all_pages = set()
    old = {page for rows in selected.values() for page, _, _ in rows}
    known = {line for rows in selected.values() for _, _, line in rows}
    for source, current in [("test", selected["test"]), ("val", selected["dev"]),
                            ("train", selected["calib"] + selected["train-expanded"])]:
        path = cache / f"annotations_{source}.json"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256[source]:
                raise ValueError(f"Unexpected annotation revision in {path}")
        with path.open(encoding="utf-8") as stream:
            pages, pool = eligible(stream)
        capped = [r for rows in pool.values() for r in rows[:3]]
        if pages & all_pages or capped[:len(current)] != current:
            raise ValueError(f"Shared pages or changed selection for {source}")
        all_pages.update(pages)
        fresh = [rows for page, rows in pool.items() if page not in old]
        labels = [label for rows in fresh for _, _, label in rows[:3]]
        print(source, "pages", len(pages), "eligible pages", len(pool),
              "eligible lines", sum(map(len, pool.values())), "capped", len(capped),
              "unused eligible pages", len(fresh), "unused lines", sum(map(len, fresh)),
              "unused capped", len(labels), "new distinct capped labels", len(set(labels) - known))
        known.update(labels)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=ROOT / ".local/hw-public-sources")
    audit(cli.parse_args().cache)
