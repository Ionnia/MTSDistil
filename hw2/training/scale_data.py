"""Prepare 12k examples from official sources, with frozen and additional held-out sets."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import shutil
import tarfile
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image
from public_data import BASE, NS, add, clean, fetch, ink_image, mix
from expand_train import FULL
from check_school_pool import SHA256

COUNTS = {"dev-extra": 128, "test-extra": 256, "train": 4000}
# Duplicate photographs in the pinned revision. Prefer the earlier training
# filename where applicable, then the lexicographically smaller filename.
ALIASES = {
    **{f"ru-95_{i + 850}.JPG": f"ru-5_{i}.JPG" for i in range(77, 89)},
    "ru-33_326.jpeg": "ru-30_284.jpeg",
    "ru-33_327.jpeg": "ru-30_295.jpeg",
    "ru-33_328.jpeg": "ru-30_298.jpeg",
    "ru-33_329.jpeg": "ru-30_299.jpeg",
    "ru-33_330.jpeg": "ru-30_300.jpeg",
    "ru-30_301.jpeg": "ru-33_331.jpeg",
    "ru-33_332.jpeg": "ru-30_302.jpeg",
}
OLD = {
    "train": "98cf0941c0b5b8f0565c536f11beaefdb803acb339f3b0a6bc6fb4d2a8f0d284",
    "calib": "c458bff9324de6abdf0dce2c2f0ff2cc1c4f06f55c3e08a94e754bfc7ffac06f",
    "dev": "7761142f79cd3cf2ad48a1131d222b3bc17015f61ab8e5fd571a16b37d7786d3",
    "test": "6d3c5e7ea54752f9034080d13830550390d223c24de3f19e4b6dee92792ada7e",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def norm(text):
    text = unicodedata.normalize("NFKC", text)
    if text.startswith("$"):
        return "".join(text.split())
    return "".join(c for c in text.casefold().replace("ё", "е") if c.isalnum())


def download(args):
    url, dest = args
    for attempt in range(4):
        try:
            fetch(url, dest)
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3)
    print("downloaded", dest.name, dest.stat().st_size, flush=True)
    return sha(dest)


def bounds(word):
    coords = word["segmentation"][0]
    x, y = coords[::2], coords[1::2]
    return min(x), min(y), max(x), max(y)


def line(words, boxes, page):
    if not 2 <= len(words) <= 12:
        return
    parts = []
    for index in words:
        a, b, c, d, label = boxes[index]
        if not label or re.search(r"[$*#?<>\[\]{}|�]", label):
            return
        parts.append((a, label, b, c, d))
    left, labels, top, right, bottom = zip(*sorted(parts))
    caption = " ".join(labels)
    if len(caption) > 95 or len(re.findall("[а-яА-ЯёЁ]", caption)) < 5:
        return
    x, y = math.floor(min(left)) - 2, math.floor(min(top)) - 2
    r, t = math.ceil(max(right)) + 2, math.ceil(max(bottom)) + 2
    if x <= 0 or y <= 0 or r >= page["width"] or t >= page["height"]:
        return
    if not 3 < (r - x) / (t - y) < 22:
        return
    overlap = 0
    for i, (a, b, c, d, _) in enumerate(boxes):
        if i in words:
            continue
        if x <= (a + c) / 2 < r and y <= (b + d) / 2 < t:
            return
        overlap += max(0, min(r, c) - max(x, a)) * max(0, min(t, d) - max(y, b))
    fraction = overlap / ((r - x) * (t - y))
    if fraction <= 0.10:
        return fraction, caption, (x, y, r, t)


def candidates(path, excluded):
    obj = json.loads(path.read_bytes())
    pages = {p["id"]: p for p in obj["images"]}
    boxes = defaultdict(list)
    groups = defaultdict(lambda: defaultdict(list))
    for item in obj["annotations"]:
        if item["category_id"] > 2:
            continue
        page = item["image_id"]
        attrs = item["attributes"]
        label = "" if attrs.get("occluded") else clean(attrs.get("translation") or "")
        if item["category_id"] == 0 and "group_id" in item:
            groups[page][item["group_id"]].append(len(boxes[page]))
        boxes[page].append((*bounds(item), label))
    del obj
    order = sorted(groups)
    random.Random(42).shuffle(order)
    for i in order:
        page = pages[i]
        name = "ru-" + page["file_name"]
        if name in excluded or name in ALIASES:
            continue
        rows = []
        for gid, words in groups[i].items():
            result = line(words, boxes[i], page)
            if result:
                fraction, label, rect = result
                rows.append((fraction, gid, label, rect))
        if rows:
            yield name, sorted(rows)


def select(path, n, excluded, used):
    pools = [(name, iter(rows)) for name, rows in candidates(path, excluded)]
    selected = defaultdict(list)
    while True:
        start = len(used)
        for name, rows in pools:
            for fraction, gid, label, rect in rows:
                key = norm(label)
                if key not in used:
                    selected[name].append((gid, label, rect, fraction))
                    used.add(key)
                    n -= 1
                    if n == 0:
                        return selected
                    break
        require(len(used) > start, f"Missing {n} eligible rows")


def school_data(cache, out, old, ru, prior):
    used = {norm(r["reference"]) for r in old + ru if r.get("group", "text") == "text"}
    pages = {r["page"] for r in old + ru if r.get("group", "text") == "text"}
    hashes = {}
    result = {}
    with zipfile.ZipFile(cache / "images.zip") as z:
        names = {Path(s).name: s for s in z.namelist()}

        def photo(name):
            data = z.read(names[name.removeprefix("ru-")])
            hashes[name] = hashlib.sha256(data).hexdigest()
            return data

        prior_text = [r for r in prior if r["group"] == "text"]
        prior_pages = {r["page"] for r in prior_text}
        # Verify the entire archive before selecting crops, independent of suffix or case.
        by_digest = defaultdict(list)
        for entry in z.infolist():
            name = Path(entry.filename).name
            if not name.startswith(".") and entry.file_size:
                by_digest[hashlib.sha256(z.read(entry)).hexdigest()].append(
                    "ru-" + name
                )
        aliases = {}
        for dup in by_digest.values():
            if len(dup) == 1:
                continue
            canonical, *rest = sorted(
                dup, key=lambda n: (n not in pages, n not in prior_pages, n)
            )
            for alias in rest:
                require(
                    alias not in pages | prior_pages, ("duplicate frozen page", dup)
                )
                require(photo(alias) == photo(canonical), alias)
                del hashes[alias], hashes[canonical]
                aliases[alias] = canonical
        print("Verified duplicate photographs", aliases, flush=True)
        require(aliases == ALIASES, "Unexpected duplicate list")
        for page in sorted(pages | prior_pages):
            photo(page)
        require(all(hashes[r["page"]] == r["photo_sha256"] for r in ru), "RU photo")
        for split, src in [("dev-extra", "val"), ("train", "train")]:
            chosen = select(
                cache / f"annotations_{src}.json",
                COUNTS[split],
                pages | prior_pages if src == "val" else pages,
                (
                    used | {norm(r["reference"]) for r in prior_text}
                    if src == "val"
                    else used
                ),
            )
            pages.update(chosen)
            used.update(
                norm(label) for entries in chosen.values() for _, label, _, _ in entries
            )
            print(split, len(chosen), "pages", flush=True)
            records = result[split] = []

            def process(pair):
                page, entries = pair
                crops = []
                with Image.open(io.BytesIO(photo(page))) as image:
                    for gid, label, rect, fraction in entries:
                        crop = image.crop(rect).convert("RGB")
                        crop.thumbnail((1500, 180))
                        key = Path(page).stem + "-" + str(gid)
                        crops.append(
                            add(
                                out,
                                split,
                                "text",
                                key,
                                page,
                                label,
                                crop,
                                dict(
                                    polygon_group=gid,
                                    box=rect,
                                    photo_sha256=hashes[page],
                                    foreign_bbox_fraction=round(fraction, 6),
                                ),
                            )
                        )
                return crops

            with ThreadPoolExecutor(4) as workers:
                for i, crops in enumerate(workers.map(process, chosen.items()), 1):
                    records.extend(crops)
                    if i % 250 == 0:
                        print("photos", i, flush=True)
    require(len(set(hashes.values())) == len(hashes), "Repeated JPEG")
    return result, hashes


def math_data(cache, out, old, prior):
    by_source = {"train": "train", "valid": "dev-extra", "test": "test-extra"}
    result = {s: [] for s in COUNTS}
    used = {norm(r["reference"]) for r in old if r["group"] == "formula"}
    prior_labels = {norm(r["reference"]) for r in prior if r["group"] == "formula"}
    used_images = {r["sha256"] for r in old}
    prior_images = {r["sha256"] for r in prior}
    with tarfile.open(cache / "full.tgz", "r|gz") as tar:
        for item in tar:
            if not item.name.endswith(".inkml"):
                continue
            src = item.name.rsplit("/", 2)[-2]
            if src not in by_source:
                continue
            split = by_source[src]
            xml = ET.fromstring(tar.extractfile(item).read())
            attrs = {v.attrib["type"]: v.text for v in xml.findall(NS + "annotation")}
            label = clean(attrs.get("normalizedLabel") or "")
            if not 1 <= len(label) <= 96:
                continue
            ref = "$" + label + "$"
            if norm(ref) in used or (split != "train" and norm(ref) in prior_labels):
                continue
            key = "mw-" + attrs["sampleId"]
            image = ink_image(xml)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            digest = hashlib.sha256(buffer.getvalue()).hexdigest()
            if digest in used_images or (split != "train" and digest in prior_images):
                continue
            used.add(norm(ref))
            used_images.add(digest)
            result[split].append(add(out, split, "formula", key, key, ref, image))
            if len(result[split]) == COUNTS[split]:
                print("formulas", split, len(result[split]), flush=True)
                del by_source[src]
                if not by_source:
                    break
    require(not by_source, by_source)
    return result


def build(cache, out, previous, ru, target):
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    old = []
    for split, digest in OLD.items():
        name = split + ".jsonl"
        require(sha(previous / name) == digest, name)
        if split == "train":
            prior = read(previous / name)
            continue
        shutil.copyfile(previous / name, out / name)
        old.extend(read(previous / name))
    for r in old:
        dest = out / r["image"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(previous / r["image"], dest)
        require(sha(dest) == r["sha256"], r["id"])
    urls = {"images.zip": BASE + "images.zip", "full.tgz": FULL}
    for src in ("train", "val"):
        name = "annotations_" + src + ".json"
        urls[name] = BASE + name
    with ThreadPoolExecutor(4) as pool:
        paths = {k: pool.submit(download, (v, cache / k)) for k, v in urls.items()}
        for src in ("train", "val"):
            require(paths["annotations_" + src + ".json"].result() == SHA256[src], src)
        paths["full.tgz"].result()
        formulas = pool.submit(math_data, cache, out, old, prior)
        paths["images.zip"].result()
        txt, hashes = school_data(cache, out, old, ru, prior)
        forms = formulas.result()
    ids = {r["id"] for r in old + ru}
    images = {r["sha256"] for r in old + ru}
    for split, rows in forms.items():
        items = txt.get(split, []) + rows
        if split in txt:
            with ThreadPoolExecutor(4) as workers:
                items.extend(
                    workers.map(lambda a, b: mix(out, split, a, b), txt[split], rows)
                )
        if split != "train":
            for field in ("id", "sha256", "page"):
                require(
                    not {r[field] for r in items}.intersection(r[field] for r in prior),
                    field,
                )
        for r in items:
            require(r["id"] not in ids and r["sha256"] not in images, r["id"])
            ids.add(r["id"])
            images.add(r["sha256"])
        (out / (split + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items)
        )
        print("built", split, len(items), flush=True)
    (out / "photos.json").write_text(json.dumps(hashes, sort_keys=True, indent=2))
    summary = {
        "sources": {
            k: {"url": v, "sha256": paths[k].result()} for k, v in urls.items()
        },
        "manifests": {p.name: sha(p) for p in sorted(out.glob("*.json*"))},
    }
    with zipfile.ZipFile(target / "public.zip", "w") as archive:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(out))
    summary["archive_sha256"] = sha(target / "public.zip")
    (target / "provenance.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    (previous,) = Path("/kaggle/input").rglob("train.jsonl")
    build(
        Path("/kaggle/temp/cache"),
        Path("/kaggle/temp/public"),
        previous.parent,
        read(Path("inputs.jsonl")),
        Path("/kaggle/working"),
    )
