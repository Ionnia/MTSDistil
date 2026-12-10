"""Recalculate paired latency, draft stability and quality from Simulator event logs. No model needed."""
import argparse
from bisect import bisect_right
import gzip
from hashlib import sha256
import json
import math
from os.path import commonprefix
from pathlib import Path
import re
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from replay import distance, markdown, normalize, p95

BASE = json.loads((HERE.parent / "ios/evidence/ce-q8/manifest.json").read_text())
GRIDS = [(x*28, (96//x)*28) for x in (12, 16, 24, 32, 48)]
ARMS = ("after", "live")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def readlines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def stats(values):
    return dict(p50=median(values), p95=p95(values), max=max(values))


def timing(values):
    # Count a missing presentation as a deadline miss even when estimating the percentile.
    times = [math.inf if x is None else x for x in values]
    return {**{k: v if math.isfinite(v) else None for k, v in stats(times).items()},
            "missing": times.count(math.inf), "within_200": sum(t <= 200 for t in times),
            "p95_pass": p95(times) <= 200, "all_pass": max(times) <= 200}


def substantive(text):
    return any(c.isalnum() for c in text)


def measure(row, reference):
    """Do not credit an older revision or a grey completion to the final OCR."""
    ui, jobs = row["ui"], row["jobs"]
    n, zero = len(row["frames"]), row["frames"][-1]["arrive_ms"]
    last = jobs[-1]
    current = [u for u in ui if u["rev"] == n]

    def first(predicate):
        return next((u["at_ms"] - zero for u in current if predicate(u)), None)

    final = first(lambda u: u["done"] and u["text"].strip() and last["finish_reason"] == "stop")
    first_ms = first(lambda u: u["piece"].strip())
    content_ms = first(lambda u: substantive(u["piece"]))
    shown = [normalize(u["text"]) for u in ui]
    count = bisect_right([u["at_ms"] for u in ui], zero+200)
    preview = shown[count-1] if count else ""
    future = [preview, *shown[count:]]
    stable = commonprefix(future) if final is not None else ""
    correct = commonprefix([reference, stable])
    changed = [not b.startswith(a) for a, b in zip(shown, shown[1:])]
    return dict(id=row["id"], first_ms=first_ms, content_ms=content_ms, final_ms=final,
                wait_ms=last["start_ms"]-zero, inference_ms=last["end_ms"]-last["start_ms"],
                jobs=len(jobs), generated=sum(j["generated"] for j in jobs),
                cancelled=sum(j["cancelled"] for j in jobs),
                busy_ms=sum(j["end_ms"]-j["start_ms"] for j in jobs),
                raw=last["raw"], markdown=last["markdown"],
                ref=reference, preview=preview, preview_rev=ui[count-1]["rev"] if count else 0,
                latest=n, stable=stable, correct=correct,
                rewrites=sum(changed), revised_after_deadline=preview != stable,
                arrived_by_end=any(u["at_ms"] <= zero and u["text"].strip() for u in ui))


def quality(records, field):
    edits = sum(distance(r["ref"], normalize(r[field])) for r in records)
    chars = sum(len(r["ref"]) for r in records)
    return dict(exact=sum(normalize(r[field]) == r["ref"] for r in records),
                edits=edits, chars=chars, cer=edits/chars)


def summarize(items):
    def count(predicate):
        return sum(bool(predicate(r)) for r in items)

    def by(r, key, limit):
        return r[key] is not None and r[key] <= limit

    return {
        "n": len(items),
        **{k: timing([r[k] for r in items]) for k in ("first_ms", "content_ms", "final_ms")},
        **{k: stats([r[k] for r in items]) for k in ("wait_ms", "inference_ms")},
        **{k: sum(r[k] for r in items) for k in ("jobs", "cancelled", "generated", "busy_ms", "rewrites")},
        **{k: quality(items, k) for k in ("raw", "markdown")},
        "completed": count(lambda r: r["final_ms"] is not None),
        "hw3_first": count(lambda r: by(r, "first_ms", 1000)),
        "hw3_final": count(lambda r: by(r, "final_ms", 2000)),
        "hw3_both": count(lambda r: by(r, "first_ms", 1000) and by(r, "final_ms", 2000)),
        "exact_done_200": count(lambda r: by(r, "final_ms", 200) and normalize(r["markdown"]) == r["ref"]),
        "any_rewrite": count(lambda r: r["rewrites"]),
        "visible_at_last_input": count(lambda r: r["arrived_by_end"]),
        "at_200": {
            "visible": count(lambda r: r["preview"]),
            "old": count(lambda r: r["preview"] and r["preview_rev"] < r["latest"]),
            "exact": count(lambda r: r["preview"] == r["ref"]),
            "same_as_output": count(lambda r: r["preview"] and r["preview"] == normalize(r["markdown"])),
            "whole_preview_stable": count(lambda r: r["preview"] and not r["revised_after_deadline"]),
            "whole_preview_stable_correct": count(lambda r: substantive(r["preview"])
                                                   and r["preview"] == r["correct"]),
            "stable_prefix": count(lambda r: substantive(r["stable"])),
            "stable_correct_prefix": count(lambda r: substantive(r["correct"])),
            "stable_correct_chars": sum(len(r["correct"]) for r in items if substantive(r["correct"])),
            "revised": count(lambda r: r["revised_after_deadline"]),
        },
    }


def verify_images(folder, planned, jobs):
    from PIL import Image, ImageOps

    for f in planned:
        path = folder / f["path"]
        require(sha256(path.read_bytes()).hexdigest() == f["sha256"], path)
    for j in jobs:
        path = folder / planned[j["rev"]-1]["path"]
        with Image.open(path) as im:
            size = max(GRIDS, key=lambda xy: min(xy[0]*im.height, xy[1]*im.width))
            require(im.mode == "RGB" and (j["width"], j["height"]) == size, path)
            rgb = ImageOps.pad(im, size, method=Image.Resampling.LANCZOS, color="white")
            require(sha256(rgb.tobytes()).hexdigest() == j["rgb_sha256"], path)


def check_row(row, planned):
    key = (row["id"], row["arm"])
    frames, jobs, ui = row["frames"], row["jobs"], row["ui"]
    n = len(planned)
    require(row["active"] and row["peak_bytes"] > 0 and len(frames) == n, key)
    times = [f["arrive_ms"] for f in frames]
    require(times == sorted(times) and times[0] >= row["start_ms"], key)
    for i, frame in enumerate(frames):
        require(frame["rev"] == i+1 and frame["sha256"] == planned[i]["sha256"], (key, i))
    by_rev = {job["rev"]: job for job in jobs}
    require(len(by_rev) == len(jobs) and list(by_rev) == sorted(by_rev)
            and jobs[-1]["rev"] == n and (key[1] == "live" or len(jobs) == 1), key)
    previous = row["start_ms"]
    for j in jobs:
        rev = j["rev"]
        require(previous <= j["dispatch_ms"] <= j["start_ms"] <= j["end_ms"]
                and rev == bisect_right(times, j["dispatch_ms"]), (key, rev, "dispatch"))
        require((j["width"], j["height"]) in GRIDS and j["image_tokens"] == 96
                and (j["prefix"], j["suffix"]) == (79, 6)
                and j["cached"] == (0 if key[1] == "cold" else 79), (key, rev, "tokens"))
        require(j["finish_reason"] in ("stop", "length", "cancel")
                and j["cancelled"] == (j["finish_reason"] == "cancel")
                and 0 <= j["generated"] <= 128 and
                (j["finish_reason"] != "length" or j["generated"] == 128), (key, rev, "finish"))
        if not j["cancelled"]:
            require(markdown(normalize(j["raw"])) == j["markdown"], (key, rev, "format"))
        previous = j["end_ms"]

    previous, previous_rev = row["start_ms"], 0
    for u in ui:
        j = by_rev[u["rev"]]
        require(j["start_ms"] <= u["sent_ms"] <= u["sample_ms"] < u["at_ms"]
                and previous <= u["sample_ms"] and previous_rev <= u["rev"],
                (key, u["rev"], "presentation"))
        require(u["rev"] == n or u["sent_ms"] < times[-1], (key, u["rev"], "stale draft"))
        if u["done"]:
            require(not j["cancelled"] and u["text"] == j["markdown"] and u["piece"] == j["raw"]
                    and u["sent_ms"] >= j["end_ms"], (key, u["rev"], "done"))
        else:
            require(j["raw"].startswith(u["piece"]) and u["text"].startswith(u["piece"]),
                    (key, u["rev"], "stream"))
            if u["text"] != u["piece"]:
                require(any(old["raw"].startswith(u["text"]) or old["markdown"] == u["text"]
                            for rev, old in by_rev.items() if rev < u["rev"]),
                        (key, u["rev"], "grey completion without an earlier draft"))
        previous = u["at_ms"]
        previous_rev = u["rev"]
    require(not any(u["done"] and u["rev"] == n for u in ui[:-1]), (key, "final overwritten"))


def check_environment(folder, manifest, rows):
    env = json.loads((folder / "environment.json").read_text())
    require(env["type"].endswith(".iPad-Pro-11-inch-3rd-generation")
            and env["runtime"].endswith(".iOS-27-0") and env["release"] == "b13083"
            and env["sampling"] == "greedy" and env["threads"] == 8 and env["context"] == 2048
            and env["limit"] == 128 and env["weights"] == BASE["weights"]
            and env["system"] == BASE["system"] and env["budget"] == 96 and env["cache"]
            and not env["gpu"] and not env["blas"] and env["chip"] == "Apple M4 Pro"
            and env["manifest_sha256"] == sha256(manifest.read_bytes()).hexdigest(),
            "wrong profile, build, weights or input")
    memory = readlines(folder / "memory.jsonl")
    require(memory[0]["headroom_est_bytes"] >= 10*(1 << 30)
            and all(m["pressure_level"] == 1 and m["headroom_est_bytes"] >= 5*(1 << 30)
                    and not m["swap_used_bytes"] and not m["swapout_pages"] for m in memory),
            "host memory gate")
    log = gzip.decompress((folder / "app.log.gz").read_bytes()).decode("utf-8", "replace")
    jobs = [j for row in rows for j in row["jobs"]]
    require(re.findall(r"padded_rgb_sha256 ([a-f0-9]{64})", log) == [j["rgb_sha256"] for j in jobs],
            "RGB log")
    batches = aborted = 0
    for job, block in zip(jobs, log.split("padded_rgb_sha256 ")[1:], strict=True):
        decoded = re.findall(r"decoding image batch 1/1, n_tokens_batch = (\d+)", block)
        require(decoded == ["96"] or (job["cancelled"] and not decoded), "image tokens")
        batches += len(decoded)
        if "failed" in block:
            require(job["cancelled"] and re.findall(r"compute status: (-?\d+)", block) == ["1"]
                    and re.findall(r"failed with error (-?\d+)", block) == ["1"], "unexpected failure")
            aborted += 1
    require(re.findall(r"mtmd_backends: using (\w+) backend", log) == ["CPU"]
            and re.findall(r"sched_reserve:\s+(\w+) compute buffer size", log) == ["CPU"]
            and re.search(r"llama_context: n_ctx\s+= 2048", log), "backend")
    for part in ("add_text: <|im_start|>system\n" + BASE["system"] + "<|im_end|>\n<|im_start|>user\n",
                 "add_text: <|vision_start|>", "add_text: <|vision_end|>",
                 "add_text: <|im_end|>\n<|im_start|>assistant\n"):
        require(log.count(part) == len(jobs), "ChatML")
    return dict(min_headroom_bytes=min(m["headroom_est_bytes"] for m in memory),
                binary_sha256=env["binary_sha256"],
                image_batches=batches, cancelled_before_image_decoder=len(jobs)-batches,
                graph_aborts=aborted,
                peak_bytes=max(r["peak_bytes"] for r in rows), weights_bytes=sum(
                    w["bytes"] for w in env["weights"].values()))


def report(folder, words, images, details):
    manifest = HERE / ("words" if words else "fixtures") / "manifest.json"
    samples = json.loads(manifest.read_text())["samples"]
    rows = readlines(folder / "rows.jsonl")
    control = [x for x in BASE["samples"][1:] if x["group"] == ("text" if words else "formula")
               and not x["id"].startswith(("ru-2805-", "ru-2807-"))]
    require(len(rows) == 2 * len(samples) + 1 and len(samples) == len(control), "row count")
    summary = check_environment(folder, manifest, rows)
    for a, b in zip(rows, rows[1:]):
        require(a["peak_bytes"] <= b["peak_bytes"] and
                max([a["jobs"][-1]["end_ms"], *[u["at_ms"] for u in a["ui"]]]) < b["start_ms"]
                and not b["load_ms"] and not any(j["load_ms"] for j in b["jobs"]), "session order")
    cold = rows[0]
    dev = BASE["samples"][0]
    require(cold["arm"] == "cold" and cold["id"] == dev["id"] and
            cold["load_ms"] == cold["jobs"][0]["load_ms"] > 0, "cold")
    check_row(cold, [dev])
    metrics = measure(cold, dev["reference"])
    summary["cold"] = dict(load_ms=cold["load_ms"], first_ms=metrics["first_ms"],
                           final_ms=metrics["final_ms"], id=cold["id"])

    paired = {arm: [] for arm in ARMS}
    deviations = []
    for i, (sample, ref) in enumerate(zip(samples, control)):
        planned = sample["frames"]
        key = sample["id"]
        require(key == ref["id"] and sample["expected"] == ref["reference"]
                and planned[-1]["sha256"] == ref["sha256"]
                and all(f["stroke"] == k and f["final"] == (k == len(planned))
                        for k, f in enumerate(planned, 1)), key)
        pair = rows[i*2+1:i*2+3]
        require(tuple(r["arm"] for r in pair) == (ARMS[::-1] if i % 2 else ARMS), key)
        for row in pair:
            require(row["id"] == key, key)
            check_row(row, planned)
            if images:
                verify_images(manifest.parent, planned, row["jobs"])
            deviations.extend(abs(f["arrive_ms"]-row["start_ms"]-p["at_ms"])
                              for f, p in zip(row["frames"], planned))
            metrics = measure(row, normalize(ref["reference"]))
            if details:
                print(row["arm"], json.dumps(metrics, ensure_ascii=False))
            paired[row["arm"]].append(metrics)
        a, b = (r["jobs"][-1] for r in pair)
        require(all(a[k] == b[k] for k in ("width", "height", "rgb_sha256")), (key, "final RGB"))

    summary.update({k: summarize(v) for k, v in paired.items()})
    pairs = list(zip(paired["after"], paired["live"]))
    duration = [s["frames"][-1]["at_ms"] for s in samples]
    summary.update(planned_ms=stats(duration), abs_delivery_error_ms=stats(deviations),
                   input_frames=len(deviations)//2, in_5_15_s=sum(5000 <= ms <= 15000 for ms in duration),
                   raw_different=[a["id"] for a, b in pairs if a["raw"] != b["raw"]],
                   markdown_different=[a["id"] for a, b in pairs if a["markdown"] != b["markdown"]])
    for key in ("first_ms", "final_ms"):
        deltas = [b[key]-a[key] for a, b in pairs if a[key] is not None and b[key] is not None]
        summary["live_minus_after_"+key] = dict(n=len(deltas), p50=median(deltas) if deltas else None,
                                               live_faster=sum(d < 0 for d in deltas))
    return summary


def compare_repeat(folder):
    original = HERE / "evidence"
    require(json.loads((folder / "environment.json").read_text()) ==
            json.loads((original / "environment.json").read_text()), "changed repeat conditions")
    first, second = (readlines(d / "rows.jsonl") for d in (original, folder))
    changed = []
    for a, b in zip(first, second, strict=True):
        key = (a["arm"], a["id"])
        x, y = a["jobs"][-1], b["jobs"][-1]
        require(key == (b["arm"], b["id"]) and x["rgb_sha256"] == y["rgb_sha256"], key)
        if any(x[k] != y[k] for k in ("raw", "markdown", "finish_reason")):
            changed.append(list(key))
    return dict(n_including_cold=len(first), different=changed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    series = parser.add_mutually_exclusive_group()
    series.add_argument("--words", action="store_true")
    series.add_argument("--repeat", action="store_true", help="compare with first formula session")
    parser.add_argument("--images", action="store_true", help="verify local pre-rendered frames with Pillow")
    parser.add_argument("--details", action="store_true", help="print per-line metrics")
    parser.add_argument("--write", action="store_true", help="save recalculated summary")
    args = parser.parse_args()
    name = "words-evidence" if args.words else "evidence-repeat" if args.repeat else "evidence"
    folder = args.folder or HERE / name
    result = report(folder, args.words, args.images, args.details)
    if args.repeat:
        result["repeat"] = compare_repeat(folder)
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    path = folder / "summary.json"
    if args.write:
        path.write_text(text + "\n")
    require(json.loads(path.read_text()) == result, f"summary mismatch {path}")
    print(text)
