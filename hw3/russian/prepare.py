"""Recreate crops from the pinned official test. No model outputs are read."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import random
import sys

from PIL import Image, ImageChops, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from check_school_pool import RESULTS, SHA256, eligible

DATA = ROOT / "data/school-ru-test"
TEST = ROOT / ".local/hw-public-sources/annotations_test.json"
MANIFEST = HERE / "inputs.jsonl"
SPLITS = ("test", "dev", "calib", "train-expanded")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def old_data():
    return {split: [r for r in lines(RESULTS / (split + ".jsonl")) if r["group"] == "text"]
            for split in SPLITS}


def check_split(rows):
    old = old_data()
    prior = [r for s in old.values() for r in s]
    pilot = [r for r in lines(RESULTS / "train.jsonl") if r["group"] == "text"]
    require(all(r in old["train-expanded"] for r in pilot), "pilot train coverage")
    for key in ("page", "id", "sha256"):
        require(not {r[key] for r in prior} & {r[key] for r in rows}, key)
    for key in ("id", "sha256"):
        require(len(set(r[key] for r in rows)) == len(rows) == 426, key)
    require(Counter(Counter(r["page"] for r in rows).values()) == {3: 142}, "pages")
    require(len({r["photo_sha256"] for r in rows}) == 142, "photos")
    known = {r["reference"] for r in prior}
    seen = set()
    for r in rows:
        label = r["reference"]
        require(r["novel"] == (label not in known and label not in seen), r["id"])
        seen.add(label)
    require(len(seen - known) == 415, "novel")
    require(sum(bool(r["foreign_categories"]) for r in rows) == 199, "foreign centers")
    print("Previous labels by split", {name: sum(r["reference"] in {s["reference"] for s in sample}
          for r in rows) for name, sample in old.items()})
    print("Previously seen occurrences", sum(r["reference"] in known for r in rows),
          "within-new repeats of novel labels", sum(r["reference"] not in known for r in rows) - 415,
          "foreign centers", Counter(k for r in rows for k in set(r["foreign_categories"])))


def bounds(word):
    points = word["segmentation"][0]
    x, y = points[::2], points[1::2]
    return min(x), min(y), max(x), max(y)


def prepare():
    require(sha(TEST) == SHA256["test"], TEST)
    with TEST.open() as stream:
        _, pool = eligible(stream)
    obj = json.loads(TEST.read_bytes())
    info = {"ru-" + i["file_name"]: i for i in obj["images"]}
    words = defaultdict(list)
    for w in obj["annotations"]:
        if w["category_id"] <= 2:
            words[w["image_id"]].append(w)
    old = old_data()
    known = {r["reference"] for s in old.values() for r in s}
    previous = iter(old["test"])
    rows, checks = [], []
    used = set()
    (DATA / "lines").mkdir(exist_ok=True, parents=True)
    for page, groups in pool.items():
        meta = info[page]
        filename = DATA / "pages" / meta["file_name"]
        photo_hash = sha(filename)
        require(photo_hash not in used, filename)
        used.add(photo_hash)
        annotations = words[meta["id"]]
        with Image.open(filename) as img:
            require(img.size == (meta["width"], meta["height"]), filename)
            for _, gid, label in groups[:3]:
                selected = [w for w in annotations if w["category_id"] == 0 and w.get("group_id") == gid]
                x1, y1, x2, y2 = zip(*(bounds(w) for w in selected))
                left, top = max(0, math.floor(min(x1))-2), max(0, math.floor(min(y1))-2)
                right = min(img.width, math.ceil(max(x2))+2)
                bottom = min(img.height, math.ceil(max(y2))+2)
                box = (left, top, right, bottom)
                foreign = []
                for w in annotations:
                    if w in selected:
                        continue
                    a, b, c, d = bounds(w)
                    if left <= (a+c)/2 < right and top <= (b+d)/2 < bottom:
                        foreign.append(w["category_id"])
                key = f"ru-{filename.stem}-{gid}"
                crop = img.crop(box).convert("RGB")
                crop.thumbnail((1500, 180))
                prior = next(previous, None)
                if prior:
                    require((prior["id"], prior["page"], prior["reference"]) == (key, page, label), key)
                    local = ROOT / ".local/hw-public-expanded" / prior["image"]
                    if local.exists():
                        require(sha(local) == prior["sha256"], local)
                        with Image.open(local) as original:
                            require(crop.size == original.size, local)
                            checks.append(ImageChops.difference(crop, original).getextrema())
                    continue
                dest = DATA / "lines" / (key + ".png")
                png = io.BytesIO()
                crop.save(png, "PNG")
                if dest.exists():
                    require(dest.read_bytes() == png.getvalue(), dest)
                else:
                    dest.write_bytes(png.getvalue())
                rows.append(dict(id=key, page=page, polygon_group=gid, reference=label,
                                 novel=label not in known, box=box, photo_sha256=photo_hash,
                                 image=str(dest.relative_to(DATA)), sha256=sha(dest),
                                 foreign_categories=foreign))
                known.add(label)
    require(all(not high for extrema in checks for _, high in extrema), "previous RGB mismatch")
    print("Matched previous crops", len(checks), "max channel differences",
          Counter(max(high for low, high in extrema) for extrema in checks))
    check_split(rows)
    return rows


def review(rows):
    picks = random.Random(42).sample(range(len(rows)), 24)
    extras = sorted((i for i, r in enumerate(rows) if r["foreign_categories"] and i not in picks),
                    key=lambda i: -len(rows[i]["foreign_categories"]))[:12]
    for index in range(0, len(picks + extras), 12):
        sheet = Image.new("RGB", (1080, 12*125), "white")
        for n, i in enumerate((picks + extras)[index:index+12]):
            row = rows[i]
            with Image.open(DATA / row["image"]) as crop:
                crop.thumbnail((980, 122))
                sheet.paste(crop, (90, n*125))
            ImageDraw.Draw(sheet).text((4, n*125), str(i), fill="black", font_size=20)
            print(i, row["id"], row["foreign_categories"], row["reference"])
        sheet.save(DATA / f"review-{index}.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--review", action="store_true")
    args = cli.parse_args()
    rows = prepare()
    manifest = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows)
    if MANIFEST.exists():
        require(MANIFEST.read_text() == manifest, MANIFEST)
    else:
        MANIFEST.write_text(manifest)
    if args.review:
        review(rows)
