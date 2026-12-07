"""Build a reproducible small OCR corpus from the official public train/validation/test splits."""

import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import tarfile
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image, ImageDraw
import requests

REV = "a10cd26104f054dc116a9dbc4a29c34b494eb9ae"
BASE = (
    "https://huggingface.co/datasets/ai-forever/school_notebooks_RU/resolve/"
    + REV
    + "/"
)
MATH = "https://storage.googleapis.com/mathwriting_data/mathwriting-2024-excerpt.tgz"
NS = "{http://www.w3.org/2003/InkML}"
COUNTS = {"dev": 24, "test": 24, "calib": 6, "train": 72}
SPLIT = {"dev": "val", "test": "test", "calib": "train", "train": "train"}


def fetch(url, path):
    if path.exists():
        return
    tmp = path.with_suffix(path.suffix + ".downloading")
    with requests.get(url, stream=True, timeout=(30, 90)) as response:
        response.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in response.iter_content(1024 * 1024):
                f.write(chunk)
    tmp.replace(path)


def region(start, end):
    url = BASE + "images.zip?from=" + str(start) + "&to=" + str(end)
    for attempt in range(4):
        try:
            r = requests.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                timeout=(12, 45),
                stream=True,
            )
            with r:
                r.raise_for_status()
                if r.status_code != 206:
                    raise IOError("Missing ZIP range support")
                return r.content, int(r.headers["Content-Range"].split("/")[-1])
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


class RemoteZipFile(io.RawIOBase):
    """Read selected JPEGs from the 2.88 GB immutable ZIP using byte range requests."""

    def __init__(self):
        self.pos = 0
        self.total = region(0, 0)[1]
        self.buf = b""
        self.start = 0

    def tell(self):
        return self.pos

    def seek(self, o, whence=0):
        self.pos = [o, self.pos + o, self.total + o][whence]
        if self.pos < 0:
            raise OSError("negative offset")
        return self.pos

    def seekable(self):
        return True

    def read(self, n=-1):
        if n < 0:
            n = self.total - self.pos
        n = min(n, self.total - self.pos)
        if n <= 0:
            return b""
        if not (self.start <= self.pos and self.pos + n <= self.start + len(self.buf)):
            self.start = self.pos
            self.buf = region(
                self.pos, min(self.total - 1, self.pos + max(n, 4096) - 1)
            )[0]
        i = self.pos - self.start
        self.pos += n
        return self.buf[i : i + n]


def clean(s):
    return unicodedata.normalize("NFC", " ".join(s.split()))


def ink_image(xml):
    strokes = []
    for trace in xml.findall(NS + "trace"):
        coords = [tuple(map(float, p.split()[:2])) for p in trace.text.split(",")]
        strokes.append(coords)
    points = [p for s in strokes for p in s]
    xs, ys = zip(*points)
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    scale = min(112 / (height or 1), 1100 / (width or 1))
    w = max(1, round(width * scale)) + 10
    h = max(1, round(height * scale)) + 10
    image = Image.new("RGB", (w, h), "white")
    pen = ImageDraw.Draw(image)
    thickness = max(1, round(2.8 * scale))
    for s in strokes:
        p = [((x - min(xs)) * scale + 5, (y - min(ys)) * scale + 5) for x, y in s]
        if len(p) == 1:
            x, y = p[0]
            r = thickness / 2
            pen.ellipse((x - r, y - r, x + r, y + r), fill="black")
        else:
            pen.line(p, fill="black", width=thickness, joint="curve")
    return image


def add(out, split, group, key, page, label, img, extra=None):
    name = f"{split}/{group}/{key}.png"
    dest = out / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest)
    return {
        "id": key,
        "split": split,
        "group": group,
        "image": name,
        "reference": label,
        "page": page,
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        **(extra or {}),
    }


def formulas(out, cache):
    tgz = cache / "mathwriting-excerpt.tgz"
    fetch(MATH, tgz)
    docs = defaultdict(list)
    with tarfile.open(tgz) as tar:
        for item in tar:
            parts = Path(item.name).parts
            if not item.name.endswith(".inkml") or parts[-2] not in (
                "train",
                "valid",
                "test",
            ):
                continue
            xml = ET.fromstring(tar.extractfile(item).read())
            ann = {a.attrib["type"]: a.text for a in xml.findall(NS + "annotation")}
            label = clean(ann["normalizedLabel"])
            if 1 <= len(label) <= 96:
                docs[parts[-2]].append((ann["sampleId"], label, xml))
    result = {}
    used = set()
    for split, n in COUNTS.items():
        source = "valid" if split == "dev" else SPLIT[split]
        result[split] = []
        for key, label, xml in sorted(docs[source], key=lambda r: r[0]):
            if label in used:
                continue
            used.add(label)
            result[split].append(
                add(
                    out,
                    split,
                    "formula",
                    "mw-" + key,
                    "mw-" + key,
                    "$" + label + "$",
                    ink_image(xml),
                )
            )
            if len(result[split]) == n:
                break
        if len(result[split]) != n:
            raise ValueError((split, n, len(result[split])))
    return result


def schools(out, cache, splits=None):
    archive = cache / "images.zip"
    if archive.exists() and zipfile.is_zipfile(archive):
        raw = archive
    else:
        raw = RemoteZipFile()
    result = {}
    used = set()
    with zipfile.ZipFile(raw) as z:
        names = {
            Path(name).name: name
            for name in z.namelist()
            if name.lower().endswith((".jpg", ".jpeg", ".png"))
        }
        for split, n in COUNTS.items():
            if splits and split not in splits:
                continue
            fn = "annotations_" + SPLIT[split] + ".json"
            fetch(BASE + fn, cache / fn)
            obj = json.loads((cache / fn).read_bytes())
            pages = {r["id"]: r["file_name"] for r in obj["images"]}
            grouped = defaultdict(lambda: defaultdict(list))
            for row in obj["annotations"]:
                if row["category_id"] == 0 and "group_id" in row:
                    grouped[row["image_id"]][row["group_id"]].append(row)
            del obj
            ids = sorted(grouped)
            random.Random(42).shuffle(ids)
            result[split] = []
            for page in ids:
                name = pages[page]
                if name in used:
                    continue
                candidates = []
                for gid, words in sorted(grouped[page].items()):
                    if not 2 <= len(words) <= 12:
                        continue
                    valid = True
                    allpts = []
                    pieces = []
                    for w in words:
                        label = clean(w["attributes"].get("translation") or "")
                        if (
                            not label
                            or label in ("*", "###")
                            or w["attributes"].get("occluded")
                            or "$" in label
                            or "?" * 2 in label
                        ):
                            valid = False
                            break
                        xy = w["segmentation"][0]
                        pts = list(zip(xy[::2], xy[1::2]))
                        allpts += pts
                        pieces.append((min(x for x, y in pts), label))
                    if not valid:
                        continue
                    caption = " ".join(l for _, l in sorted(pieces))
                    if len(caption) > 95 or not re.search("[а-яА-ЯёЁ]", caption):
                        continue
                    x, y = zip(*allpts)
                    w = max(x) - min(x)
                    h = max(y) - min(y)
                    if not 3 < w / max(h, 1) < 22:
                        continue
                    candidates.append(
                        (
                            gid,
                            caption,
                            (
                                math.floor(min(x)) - 2,
                                math.floor(min(y)) - 2,
                                math.ceil(max(x)) + 2,
                                math.ceil(max(y)) + 2,
                            ),
                        )
                    )
                if not candidates:
                    continue
                used.add(name)
                pagefile = cache / ("school-" + Path(name).name)
                if not pagefile.exists():
                    pagefile.write_bytes(z.read(names[Path(name).name]))
                with Image.open(pagefile) as img:
                    for gid, label, rect in candidates[:3]:
                        crop = img.crop(
                            (
                                max(0, rect[0]),
                                max(0, rect[1]),
                                min(img.width, rect[2]),
                                min(img.height, rect[3]),
                            )
                        ).convert("RGB")
                        crop.thumbnail((1500, 180))
                        key = "ru-" + Path(name).stem + "-" + str(gid)
                        result[split].append(
                            add(
                                out,
                                split,
                                "text",
                                key,
                                "ru-" + name,
                                label,
                                crop,
                                {"polygon_group": gid},
                            )
                        )
                        if len(result[split]) == n:
                            break
                if len(result[split]) == n:
                    break
            if len(result[split]) != n:
                raise ValueError((split, n, len(result[split])))
            yield split, result[split]


def mix(out, split, text, form):
    with Image.open(out / text["image"]) as a, Image.open(out / form["image"]) as b:

        def resize(im):
            return im.resize(
                (max(1, round(110 * im.width / im.height)), 110),
                Image.Resampling.LANCZOS,
            )

        a, b = resize(a), resize(b)
        image = Image.new("RGB", (a.width + b.width + 16, 110), "white")
        image.paste(a)
        image.paste(b, (a.width + 16, 0))
    key = text["id"] + "--" + form["id"]
    return add(
        out,
        split,
        "mixed",
        key,
        text["page"],
        text["reference"] + " " + form["reference"],
        image,
        {"component_ids": [text["id"], form["id"]], "synthetic": True},
    )


def main(out, cache):
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    form = formulas(out, cache)
    for split, txt in schools(out, cache):
        rows = [*txt, *form[split]]
        if split in ("calib", "train", "dev"):
            rows.extend(mix(out, split, a, b) for a, b in zip(txt, form[split]))
        target = out / (split + ".jsonl")
        target.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
        print(split, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    main(args.out, args.cache)
