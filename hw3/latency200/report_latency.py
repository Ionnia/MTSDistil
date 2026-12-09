"""Recheck logs and score both archived and new dev sessions."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median

from measure_latency import FOLLOWUP, GRIDS, HERE, ORDER, configure, geometry
from report import block_data, check_images, require
from report_dev import by_group, verify
from replay import distance, normalize, p95

MANIFEST = geometry.MANIFEST
BLOCKS = ("first", "second")


def archived(budget, images):
    pages = geometry.read(geometry.TRAINED / "ce-dev/page_index.json")
    config = f"{budget}-on"
    rows = []
    for block in BLOCKS:
        folder = HERE.parent / "session/dev" / block / config
        data, _, _ = block_data(folder, "dev", block, config, MANIFEST["blocks"][block]["images"],
                                MANIFEST, pages)
        rows.extend(data)
    if images:
        check_images("dev", MANIFEST, {(str(budget), r["image"]): r["data_url_sha256"] for r in rows})
    for row in rows:
        ref = normalize(row["reference"])
        row.update(edits=distance(ref, row["markdown"]), exact=ref == row["markdown"],
                   sha256=row["data_url_sha256"])
    return rows


def timing(rows):
    first = [r["first_s"] for r in rows if r["first_s"] is not None]
    total = [r["total_s"] for r in rows]
    ready = [r for r in rows if r["first_s"] and r["finish_reason"] == "stop" and r["total_s"] <= .2]
    return dict(n=len(rows), first_p50_s=median(first), first_p95_s=p95(first), first_max_s=max(first),
                first_le_200ms=sum(v <= .2 for v in first), total_p50_s=median(total),
                total_p95_s=p95(total), complete_le_200ms=len(ready),
                exact_complete_le_200ms=sum(r["exact"] for r in ready),
                prefill_p50_ms=median(r["prefill_ms"] for r in rows),
                decode_p50_ms=median(r["decode_ms"] for r in rows))


def summarize(folder, images):
    dev = geometry.inputs() if images else None
    rows = {b: archived(b, images) for b in (225, 128)}
    with gzip.open(folder / "evidence.json.gz", "rt") as source:
        runs = json.load(source)
    with gzip.open(folder / "followup/evidence.json.gz", "rt") as source:
        runs.extend(json.load(source))
    end = 0
    for run, (block, budget) in zip(runs, ORDER + FOLLOWUP, strict=True):
        configure(budget)
        verify(run, block, budget, dev, MANIFEST)
        require(run["dev_sha256"] == MANIFEST["public_dev_sha256"], "dev hash")
        require(end < run["memory"][0]["time"] < run["memory"][-1]["time"], "order")
        end = run["memory"][-1]["time"]
        rows.setdefault(budget, []).extend(run["rows"])

    result = {}
    control = by_group(rows[225])
    for budget, group in rows.items():
        require(len(group) == len({r["sha256"] for r in group}) == 72, budget)
        require([r["image"] for r in group] == [r["image"] for r in rows[225]], "pairs")
        hits = [r for r in group if r["usage"]["prompt_tokens_details"]["cached_tokens"] == 79]
        require(len(hits) == 70, budget)
        for r in group:
            require(0 < r["prefill_ms"] <= 1000 * (r["first_s"] or r["total_s"]) and
                    0 <= r["decode_ms"] <= 1000 * r["total_s"] - r["prefill_ms"], r["image"])
        score = by_group(group)
        tests = {g: 100*(score[g]["edits"] - control[g]["edits"]) <= control[g]["chars"]
                 for g in ("text", "mixed")}
        tests["formula"] = score["formula"]["exact"] >= control["formula"]["exact"]
        tests["complete"] = all(r["first_s"] and r["finish_reason"] == "stop" for r in group)
        item = dict(quality=score, criteria=tests, all=timing(group), prefix_hits=timing(hits),
                    prefix_misses=len(group)-len(hits),
                    empty=sum(not r["first_s"] for r in group),
                    truncated=sum(r["finish_reason"] == "length" for r in group))
        if budget in GRIDS:
            item["sizes"] = dict(Counter("%dx%d" % tuple(r["size"]) for r in group))
            item["min_headroom_bytes"] = min(m["headroom_est_bytes"] for run in runs
                                             if run["budget"] == budget for m in run["memory"])
        result[str(budget)] = item
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=HERE / "dev")
    parser.add_argument("--images", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    summary = summarize(args.folder, args.images)
    path = args.folder / "summary.json"
    if args.write:
        geometry.write_json(path, summary)
    else:
        require(summary == geometry.read(path), path)
    print("Verified 5 x 72 dev requests including 5 x 70 prefix hits.")
