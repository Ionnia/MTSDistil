"""Freeze and verify causally rendered snapshots of the established MathWriting test."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys
import tarfile
import unicodedata
import xml.etree.ElementTree as ET

from PIL import Image, __version__ as pillow

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAINING = ROOT / "hw2/training"
SOURCES = ROOT / ".local/hw-public-sources"
TEST = TRAINING / "results/test.jsonl"
ORDER = ROOT / "hw3/ios/evidence/ce-q8/manifest.json"
sys.path.insert(0, str(TRAINING))
from public_data import NS, clean, ink_image


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def labels(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def selected(group):
    """Use all 24 rows in the same order as the earlier iOS control."""
    test = [json.loads(line) for line in TEST.read_text().splitlines()]
    rows = {r["id"]: r for r in test if r["group"] == group}
    order = json.loads(ORDER.read_text())["images"]
    ids = [key for key in order if key in rows]
    require(len(rows) == len(ids) == len(set(ids)) == 24, group)
    references = {labels(r["reference"]) for r in rows.values()}
    hashes = {r["sha256"] for r in rows.values()}
    for name in ("train", "train-expanded", "scale12k/train"):
        with (TRAINING / f"results/{name}.jsonl").open() as data:
            for line in data:
                row = json.loads(line)
                require(row["id"] not in rows and not rows.keys() & set(row.get("component_ids", []))
                        and row["sha256"] not in hashes and labels(row["reference"]) not in references,
                        (name, row["id"]))
    return [rows[key] for key in ids]


def snapshots(traces):
    """Consume exactly one new trace per yield. Only that prefix reaches the renderer."""
    visible = ET.Element(NS + "ink")
    previous = -1
    for i, trace in enumerate(traces):
        require(int(trace.attrib["id"]) == i, trace.attrib)
        points = [tuple(map(float, p.split())) for p in trace.text.split(",")]
        times = [t for x, y, t in points]
        require(times[0] >= previous and times[-1] > previous and times == sorted(times)
                and times[-1].is_integer() and (i or times[0] == 0), times)
        previous = int(times[-1])
        visible.append(trace)
        yield previous, len(points), ink_image(visible)


def frame(key, number, at_ms, image, **extra):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    data = buf.getvalue()
    require(image.mode == "RGB" and image.getextrema()[0][0] < 255, key)
    meta = dict(stroke=number, at_ms=at_ms, final=False, path=f"frames/{key}/{number:03}.png",
                width=image.width, height=image.height, sha256=sha(data), **extra)
    return meta, data


def add_sample(row, frames, modality, **extra):
    # The explicit end-of-line marker is for the harness only. Rendering is already complete.
    last, data = frames[-1]
    require(last["sha256"] == row["sha256"], (row["id"], "final does not match HW2"))
    path = ROOT / ".local/hw-public-expanded" / row["image"]
    if path.exists():
        require(data == path.read_bytes(), path)
    last["final"] = True
    return dict(id=row["id"], modality=modality, expected=row["reference"],
                frames=[meta for meta, _ in frames], **extra)


def math_data():
    source = SOURCES / "mathwriting-excerpt.tgz"
    digest = sha(source.read_bytes())
    require(digest == "cba038def001480a89962b25cb20a60df4c4145e94c86ef9d2af65f192cb82bc", source)
    samples, files = [], {}
    with tarfile.open(source) as archive:
        for row in selected("formula"):
            key = row["id"]
            raw = archive.extractfile(f"mathwriting-2024-excerpt/test/{key[3:]}.inkml").read()
            xml = ET.fromstring(raw)
            info = {a.attrib["type"]: a.text for a in xml.findall(NS + "annotation")}
            channels = xml.find(NS + "traceFormat").findall(NS + "channel")
            require([c.attrib["name"] for c in channels] == ["X", "Y", "T"]
                    and channels[2].attrib["units"] == "ms"
                    and info["inkCreationMethod"] == "human" and info["splitTagOriginal"] == "test"
                    and "mw-" + info["sampleId"] == key
                    and "$" + clean(info["normalizedLabel"]) + "$" == row["reference"], key)
            frames = [
                frame(key, i, at, image, points=count)
                for i, (at, count, image) in enumerate(snapshots(xml.iterfind(NS + "trace")), 1)
            ]
            samples.append(add_sample(row, frames, "math", inkml_sha256=sha(raw)))
            files.update({f["path"]: data for f, data in frames})
    return dict(source_sha256=digest, clock="InkML T (ms), end of trace", samples=samples), files


def run(folder, generate):
    parser = argparse.ArgumentParser(description=generate.__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--prepare", action="store_true", help="create missing PNGs from frozen inputs")
    actions.add_argument("--freeze", action="store_true", help="create the initial protocol and PNGs")
    args = parser.parse_args()
    manifest, files = generate()
    manifest = dict(version=1, pillow=pillow, test_sha256=sha(TEST.read_bytes()),
                    order_sha256=sha(ORDER.read_bytes()), **manifest)
    path = folder / "manifest.json"
    if args.freeze:
        with path.open("x") as out:
            out.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    require(json.loads(path.read_text()) == manifest, ("manifest drift", path))
    for relative, data in files.items():
        target = folder / relative
        if (args.prepare or args.freeze) and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as out:
                out.write(data)
        require(target.read_bytes() == data, target)
    times = [s["frames"][-1]["at_ms"] for s in manifest["samples"]]
    print(json.dumps(dict(lines=len(times), frames=len(files), total_ms=sum(times), min_ms=min(times),
                          median_ms=statistics.median(times), max_ms=max(times),
                          in_5_15_s=sum(5000 <= t <= 15000 for t in times),
                          manifest_sha256=sha(path.read_bytes()))))


if __name__ == "__main__":
    run(HERE / "fixtures", math_data)
