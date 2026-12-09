"""Verify the paired logs and reconstruct the geometry summary without loading weights."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

from PIL import Image

from measure_dev import (EXTRA_ORDER, HERE, MANIFEST, MODELS_Q8, ORDER, arguments, canvas,
                         extra_manifest, inputs, ocr, read, require, selected, write_json)
from report import check_task
from analyze import quality, time_metrics
from replay import distance, markdown, normalize, p95


def verify(run, block, budget, dev, manifest):
    mem = run["memory"]
    require(len(mem) > 1 and mem[0]["headroom_est_bytes"] >= 10 << 30 and all(
        m["pressure_level"] == 1 and m["headroom_est_bytes"] >= 5 << 30 and
        m["swap_used_bytes"] == m["swapout_pages"] == 0 for m in mem), "memory")
    args = run["args"]
    expected = arguments(budget, args[8])
    require((run["block"], run["budget"]) == (block, budget) and run["models"] == MODELS_Q8
            and run["runtime"] == MANIFEST["runtime_sha256"] and run["prompt"] == MANIFEST["prompt"]
            and all(Path(a).name == Path(b).name if i in (0, 2, 4) else a == b
                    for i, (a, b) in enumerate(zip(args, expected, strict=True))), "configuration")
    rows = run["rows"]
    require([r["image"] for r in rows] == manifest["blocks"][block]["images"], block)
    if "sha256" in manifest:
        require(run["dev_sha256"] == manifest["sha256"], block)
    log = run["log"]
    require("mtmd_backends: using MTL0 backend" in log and "offloaded 29/29 layers to GPU" in log
            and "MTL0 (Apple M4 Pro)" in log and log.count("temp = 0.000") == len(rows) + 1, block)
    warmup, *tasks = log.split("processing task, is_child = 0")[1:]
    check_task(warmup, run["warmup"], selected(ocr.LARGE, budget), False, block)
    require(run["warmup"]["usage"]["completion_tokens"] == 2, "warmup")
    for i, (row, chunk) in enumerate(zip(rows, tasks, strict=True)):
        key = row["image"]
        sample = manifest["samples"][key]
        visual = selected(row["original"], budget)
        check_task(chunk, row, visual, i > 0, key)
        size = canvas(row["original"], budget)
        require(list(size) == row["size"] and size[0]*size[1] == 784*visual, key)
        if dev:
            with Image.open(dev[key]) as source:
                require(list(source.size) == row["original"], key)
            require(hashlib.sha256(ocr.image_url(dev[key], size).encode()).hexdigest() == row["sha256"], key)
        pred = normalize(row["prediction"])
        ref = normalize(sample["reference"])
        require(markdown(pred) == row["markdown"] and row["finish_reason"] in ("stop", "length")
                and bool(pred) == bool(row["first_s"]) and
                0 < (row["first_s"] or row["total_s"]) <= row["total_s"], key)
        row.update(group=sample["group"], edits=distance(ref, row["markdown"]),
                   characters=len(ref), exact=ref == row["markdown"])


def by_group(rows):
    return {g: quality([r for r in rows if r["group"] == g]) for g in ("text", "formula", "mixed")}


def replay(pairs):
    # Exploratory only. This cannot estimate the cost of switching grids in one process.
    rows = []
    for control, candidate in pairs:
        width, height = control["original"]
        rows.append(control if 2*width <= 9*height else candidate)
    return dict(quality=by_group(rows),
                selected_225=sum(r["size"] == list(ocr.LARGE) for r in rows),
                stops=sum(r["finish_reason"] == "stop" for r in rows),
                ttft_p95_s=p95([r["first_s"] for r in rows if r["first_s"]]),
                total_p95_s=p95([r["total_s"] for r in rows]))


def switches_and_pairs(pairs):
    fixed = [(x, y) for x, y in pairs if y["size"] == list(ocr.LARGE)]
    require(all(x["sha256"] == y["sha256"] for x, y in fixed), "unchanged PNG")
    switches = sum((prev["size"] == list(ocr.LARGE)) != (curr["size"] == list(ocr.LARGE))
                   for (_, prev), (_, curr) in zip(pairs, pairs[1:]))
    return dict(n=len(pairs), switches=switches, selected_225=len(fixed),
                changed_answers_225=[x["image"] for x, y in fixed if x["prediction"] != y["prediction"]],
                faster={k: sum(bool(x[k] and y[k] and y[k] < x[k]) for x, y in pairs)
                        for k in ("first_s", "total_s")})


def summarize(runs, dev, extra=False):
    manifest = extra_manifest() if extra else MANIFEST
    order = EXTRA_ORDER if extra else ORDER
    candidate = "hybrid" if extra else 180
    n = len(manifest["samples"])
    result = {}
    previous = 0
    for run, (block, budget) in zip(runs, order, strict=True):
        verify(run, block, budget, dev, manifest)
        require(previous < run["memory"][0]["time"] < run["memory"][-1]["time"], "order")
        previous = run["memory"][-1]["time"]
    for budget in (225, candidate):
        pair = [run for run in runs if run["budget"] == budget]
        rows = [r for run in pair for r in run["rows"]]
        require(len({r["sha256"] for r in rows}) == len(rows) == n, budget)
        result[str(budget)] = dict(
            quality=by_group(rows),
            timing=time_metrics(rows),
            blocks={run["block"]: time_metrics(run["rows"]) for run in pair},
            prefix_hits=sum(r["usage"]["prompt_tokens_details"]["cached_tokens"] == 79 for r in rows),
            stops=sum(r["finish_reason"] == "stop" for r in rows),
            sizes=dict(Counter("%dx%d" % tuple(r["size"]) for r in rows)),
            peak_rss_bytes=max(run["rss"] for run in pair),
            min_headroom_bytes=min(m["headroom_est_bytes"] for run in pair for m in run["memory"]))
    a, b = result["225"], result[str(candidate)]
    base = [r for run in runs if run["budget"] == 225 for r in run["rows"]]
    cand = [r for run in runs if run["budget"] == candidate for r in run["rows"]]
    pairs = list(zip(base, cand, strict=True))
    require(all((x["image"], x["original"]) == (y["image"], y["original"]) for x, y in pairs), "pairs")
    result["paired"] = {key: dict(faster=sum(y[key] < x[key] for x, y in pairs),
                                  median_saved_s=median(x[key] - y[key] for x, y in pairs))
                        for key in ("first_s", "total_s") if all(x[key] and y[key] for x, y in pairs)}
    result["formulas"] = {name: [x["image"] for x, y in pairs if x["group"] == "formula"
                                 and x["exact"] != y["exact"] and y["exact"] == gained]
                          for name, gained in (("gained", True), ("lost", False))}
    qa, qb = a["quality"], b["quality"]
    tolerance = 0 if extra else 1
    tests = {g: 100*(qb[g]["edits"] - qa[g]["edits"]) <= tolerance*qa[g]["chars"]
             for g in ("text", "mixed")}
    tests.update(formula=qb["formula"]["exact"] >= qa["formula"]["exact"],
                 first=b["timing"]["ttft_p95_s"] < a["timing"]["ttft_p95_s"],
                 total=b["timing"]["total_p95_s"] < a["timing"]["total_p95_s"],
                 complete=all(r["stops"] == n and not r["timing"]["empty"] for r in (a, b)))
    result.update(criteria=tests, passed=all(tests.values()))
    if extra:
        result["paired_blocks"] = {
            block: switches_and_pairs(pairs[i*96:(i+1)*96]) for i, block in enumerate("ABCD")}
        result["selected_225_by_group"] = dict(Counter(
            r["group"] for r in cand if r["size"] == list(ocr.LARGE)))
        result["limited"] = {key: [r["image"] for r in rows if r["finish_reason"] == "length"]
                             for key, rows in (("225", base), ("hybrid", cand))}
        changed = [(x, y) for x, y in pairs if y["size"] != list(ocr.LARGE)]
        result["switched_to_180"] = dict(
            n=len(changed), faster={k: sum(bool(x[k] and y[k] and y[k] < x[k]) for x, y in changed)
                                    for k in ("first_s", "total_s")})
        # Diagnostic only. Both main scores above keep every limited answer.
        result["limited_pair_edits"] = {
            x["image"]: [x["edits"], y["edits"]] for x, y in pairs
            if "length" in (x["finish_reason"], y["finish_reason"])}
        return result
    result["posthoc_replay"] = replay(pairs)
    result["edit_changes"] = {
        x["image"]: [x["edits"], y["edits"]] for x, y in pairs if x["edits"] != y["edits"]}
    result["limited_180"] = [y["image"] for _, y in pairs if y["finish_reason"] == "length"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--images", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.folder is None:
        args.folder = HERE / ("dev-extra" if args.extra else "dev")
    with gzip.open(args.folder / "evidence.json.gz", "rt") as stream:
        summary = summarize(json.load(stream), inputs(args.extra) if args.images else None, args.extra)
    output = args.folder / "summary.json"
    if args.write:
        write_json(output, summary)
    else:
        require(read(output) == summary, output)
    print("Verified", 768 if args.extra else 144, "requests, criteria:", summary["criteria"])
