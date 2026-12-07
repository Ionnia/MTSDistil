"""Audit the scaled public corpus and optional Kaggle download, without a model."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "hw3"))
from scale_data import ALIASES, OLD, norm, read, require, sha, select
from check_school_pool import SHA256

RESULTS = ROOT / "hw2/training/results"
LOCKED = RESULTS / "scale12k"
RUSSIAN = ROOT / "hw3/russian/inputs.jsonl"
EXPECTED = {
    "calib": (6, 6, 6),
    "dev": (24, 24, 24),
    "test": (24, 24, 0),
    "dev-extra": (128, 128, 128),
    "test-extra": (0, 256, 0),
    "train": (4000, 4000, 4000),
}


def unpack(download, directory, provenance):
    archive = download / "public.zip"
    require(sha(archive) == provenance["archive_sha256"], archive)
    with zipfile.ZipFile(archive) as z:
        members = z.namelist()
        require(len(set(members)) == len(members), "duplicate ZIP paths")
        for name in members:
            path = (directory / name).resolve()
            require(path.is_relative_to(directory.resolve()), name)
            if not path.exists():
                z.extract(name, directory)


def inspect_rows(rows, split, photos, directory):
    groups = [
        [r for r in rows if r["group"] == group]
        for group in ("text", "formula", "mixed")
    ]
    require(
        tuple(map(len, groups)) == EXPECTED[split]
        and sum(map(len, groups)) == len(rows),
        split,
    )
    text, formula, mixed = groups
    for r in rows:
        require(
            r["split"] == split and r["image"] == f'{split}/{r["group"]}/{r["id"]}.png',
            r["id"],
        )
        require(bool(r.get("synthetic")) == (r["group"] == "mixed"), r["id"])
        require(sha(directory / r["image"]) == r["sha256"], r["image"])
    for r in text:
        require(
            r["id"] == Path(r["page"]).stem + "-" + str(r["polygon_group"]), r["id"]
        )
        require(photos[r["page"]] == r.get("photo_sha256", photos[r["page"]]), r["id"])
    for r in formula:
        require(r["page"] == r["id"] and r["id"].startswith("mw-"), r["id"])
        require(
            r["reference"].startswith("$") and r["reference"].endswith("$"), r["id"]
        )
    if mixed:
        for r, a, b in zip(mixed, text, formula, strict=True):
            require(
                r["component_ids"] == [a["id"], b["id"]] and r["page"] == a["page"],
                r["id"],
            )
            require(r["reference"] == a["reference"] + " " + b["reference"], r["id"])
    counts = Counter(r["page"] for r in text)
    return dict(
        groups=dict(Counter(r["group"] for r in rows)),
        school_pages=len(counts),
        lines_per_page=dict(sorted(Counter(counts.values()).items())),
        with_foreign_box_overlap=(
            sum(r["foreign_bbox_fraction"] > 0 for r in text)
            if text and split in ("train", "dev-extra")
            else None
        ),
    )


def replay_selection(cache, provenance, splits):
    frozen = [
        r
        for s in ("dev", "test", "calib", "russian")
        for r in splits[s]
        if r["group"] == "text"
    ]
    old = [r for r in splits["train-expanded"] if r["group"] == "text"]
    for split, src in (("dev-extra", "val"), ("train", "train")):
        path = cache / f"annotations_{src}.json"
        require(sha(path) == provenance["sources"][path.name]["sha256"], path)
        avoid = frozen + old if src == "val" else frozen
        selected = select(
            path,
            EXPECTED[split][0],
            {r["page"] for r in avoid},
            {norm(r["reference"]) for r in avoid},
        )
        rows = [r for r in splits[split] if r["group"] == "text"]
        actual = [
            (
                r["page"],
                r["polygon_group"],
                r["reference"],
                r["box"],
                r["foreign_bbox_fraction"],
            )
            for r in rows
        ]
        require(
            actual
            == [
                (page, gid, label, list(rect), round(score, 6))
                for page, entries in selected.items()
                for gid, label, rect, score in entries
            ],
            split + " annotation replay",
        )
        frozen.extend(rows)


def audit(directory, download=None, cache=None):
    provenance = json.loads(((download or LOCKED) / "provenance.json").read_text())
    expected = {s + ".jsonl" for s in EXPECTED} | {"photos.json"}
    require(set(provenance["manifests"]) == expected, "manifest inventory")
    for src in ("train", "val"):
        require(
            provenance["sources"][f"annotations_{src}.json"]["sha256"] == SHA256[src],
            src,
        )
    if (LOCKED / "provenance.json").exists():
        locked = json.loads((LOCKED / "provenance.json").read_text())
        for field in ("sources", "manifests"):
            require(provenance[field] == locked[field], field)
        for name in (
            "train.jsonl",
            "dev-extra.jsonl",
            "test-extra.jsonl",
            "photos.json",
        ):
            require(sha(LOCKED / name) == locked["manifests"][name], name)
    if download:
        unpack(download, directory, provenance)
    for name, digest in provenance["manifests"].items():
        require(sha(directory / name) == digest, name)
    photos = json.loads((directory / "photos.json").read_text())
    require(not set(photos).intersection(ALIASES), "duplicate alias selected")
    require(len(set(photos.values())) == len(photos), "JPEG collision")
    splits = {s: read(directory / (s + ".jsonl")) for s in EXPECTED}
    report = {}
    for s, rows in splits.items():
        if s in OLD and s != "train":
            require(
                sha(directory / (s + ".jsonl"))
                == OLD[s]
                == sha(RESULTS / (s + ".jsonl")),
                s,
            )
        report[s] = inspect_rows(rows, s, photos, directory)
    prior = RESULTS / "train-expanded.jsonl"
    require(sha(prior) == OLD["train"], prior)
    splits["train-expanded"] = read(prior)
    splits["russian"] = [{"group": "text", **r} for r in read(RUSSIAN)]
    require(len(splits["russian"]) == 426, RUSSIAN)
    for field in ("page", "id", "sha256"):
        reserved = {
            r[field]
            for s in ("dev", "test", "calib", "train-expanded")
            for r in splits[s]
        }
        require(
            not reserved.intersection(r[field] for r in splits["russian"]),
            "russian " + field,
        )
    for r in splits["russian"]:
        require(photos[r["page"]] == r["photo_sha256"], r["id"])
        require(sha(ROOT / "data/school-ru-test" / r["image"]) == r["sha256"], r["id"])
    for s in ("dev-extra", "test-extra", "train"):
        rows = splits[s]
        others = [
            r
            for key, v in splits.items()
            for r in v
            if key != s and {key, s} != {"train", "train-expanded"}
        ]
        for field in ("id", "page", "sha256"):
            values = {r[field] for r in rows}
            if field != "page":
                require(len(values) == len(rows), s + " duplicate " + field)
            require(
                not values.intersection(r[field] for r in others),
                s + " shared " + field,
            )
        primary = [norm(r["reference"]) for r in rows if r["group"] != "mixed"]
        require(len(set(primary)) == len(primary), s + " normalized duplicates")
        require(
            not set(primary).intersection(
                norm(r["reference"]) for r in others if r["group"] != "mixed"
            ),
            s + " labels",
        )
    require(
        set(photos)
        == {r["page"] for v in splits.values() for r in v if r["group"] == "text"},
        "source photo inventory",
    )
    if cache:
        replay_selection(cache, provenance, splits)
    report["shared_with_previous_train"] = {}
    for group in ("text", "formula", "mixed"):
        current = [r for r in splits["train"] if r["group"] == group]
        previous = [r for r in splits["train-expanded"] if r["group"] == group]
        report["shared_with_previous_train"][group] = {
            field: len(
                {r[field] for r in current}.intersection(r[field] for r in previous)
            )
            for field in ("id", "sha256", "page")
        }
    report["russian_reference_matches"] = {}
    for s, rows in splits.items():
        if s == "russian":
            continue
        counts = {}
        for method, fn in (("exact", str), ("normalized", norm)):
            known = {fn(r["reference"]) for r in rows if r["group"] == "text"}
            counts[method] = sum(fn(r["reference"]) in known for r in splits["russian"])
        report["russian_reference_matches"][s] = counts
    report["russian_manifest_sha256"] = sha(RUSSIAN)
    report["excluded_photo_aliases"] = ALIASES
    report["distinct_source_photos"] = len(photos)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, default=ROOT / ".local/hw-public-12k")
    cli.add_argument(
        "--download", type=Path, help="verify and unpack this Kaggle output first"
    )
    cli.add_argument(
        "--cache", type=Path, help="also repeat school selection using these COCO files"
    )
    a = cli.parse_args()
    print(json.dumps(audit(a.directory, a.download, a.cache), indent=2))
