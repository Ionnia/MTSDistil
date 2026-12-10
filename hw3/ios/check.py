"""Recompute OCR and timing statistics and compare in-app results with the matching HW3 Metal runs."""
import argparse
import gzip
import json
from pathlib import Path
import re
from statistics import median
import sys

from profiles import SCALE, SOURCE, weights_for

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from replay import distance, markdown, normalize, p95

EVIDENCE = HERE / "evidence"


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, context):
    if not condition:
        raise ValueError(context)


def quality(results, refs, field):
    scores = {}
    for group in ["text", "formula"]:
        pairs = [(normalize(refs[r["image"]]["reference"]), normalize(r[field]))
                 for r in results if refs[r["image"]]["group"] == group]
        edits = sum(distance(a, b) for a, b in pairs)
        chars = sum(len(a) for a, _ in pairs)
        scores[group] = dict(n=len(pairs), exact=sum(a == b for a, b in pairs),
                             edits=edits, characters=chars, cer=edits/chars)
    return scores


def performance(results):
    steps = sum(max(0, r["generated"]-1) for r in results)
    elapsed = sum(r["decode_span_s"] for r in results)
    stats = {"n": len(results), "decode_steps": steps, "decode_s": elapsed, "decode_tps": steps / elapsed,
             "in_time": sum(r["first_s"] <= 1 and r["final_s"] <= 2 for r in results),
             "reused": sum(r["cached"] > 0 for r in results),
             "truncated": sum(r["finish_reason"] == "length" for r in results)}
    for key in ("first_s", "final_s"):
        samples = [r[key] for r in results]
        stats[key] = dict(p50=median(samples), p95=p95(samples))
    return stats


def summarize(folder, name, test):
    data = folder / name
    meta = read(data / "manifest.json")
    results = rows(data / "rows.jsonl")
    log = gzip.decompress((data / "app.log.gz").read_bytes()).decode("utf-8", "replace")
    selected = meta["samples"]
    ids = [r["id"] for r in selected]
    require([r["image"] for r in results] == ids == meta["images"] and
            len(set(ids)) == len(ids) and selected[0]["split"] == "dev", "input order")
    n, excess = divmod(len(ids)-1, 4)
    require(n and not excess and n <= 12, "unbalanced sample count")
    expected = []
    refs = test["samples"]
    mac = {}
    control = {"ce-q8": "225-on", "fp16": "f16-225-off", SCALE: "scale-q8-225-on"}[name]
    source = HERE.parent / ("scale12k/test" if name == SCALE else "session/test")
    require(meta["profile"] == name and meta["budget"] == 225 and
            meta["cache"] == (name != "fp16") and not meta["gpu"], "profile")
    require(meta["weights"] == weights_for(name, test), "weights")
    if name == SCALE:
        original = read(EVIDENCE / "ce-q8/manifest.json")
        require(n == 12 and selected == original["samples"], "different CE inputs")
    for block in ("first", "second"):
        block_ids = test["blocks"][block]["images"]
        for group in ("formula", "text"):
            expected.extend([k for k in block_ids if refs[k]["group"] == group][:n])
        server = source / block / control
        run = read(server / "run.json")
        require(run["models"] == meta["weights"] and run["size"] == [1260, 140] and
                run["prompt"] == meta["system"] and run["config"] == control and
                run["split"] == "test" and run["block"] == block, "Mac configuration")
        answers = rows(server / "predictions.jsonl")
        require([r["image"] for r in answers] == block_ids, "Mac input order")
        for i, r in enumerate(answers):
            cached = meta["cache"] and i > 0  # Mac starts a new process for each block.
            require(r["cache_prompt"] == cached and r["usage"]["prompt_tokens"] == 310 and
                    r["usage"]["prompt_tokens_details"]["cached_tokens"] == (79 if cached else 0)
                    and r["markdown"] == markdown(normalize(r["prediction"])), "Mac prediction")
            mac[r["image"]] = r
    require(ids[1:] == expected and meta["system"] == test["prompt"], "wrong test or prompt")
    if name == SCALE or "test_data_url_sha256" in meta:
        require(meta["test_data_url_sha256"] == {k: mac[k]["data_url_sha256"] for k in ids[1:]},
                "Mac image URL mismatch")
    for r in selected[1:]:
        ref = refs[r["id"]]
        require(r["split"] == "test" and r["sha256"] == ref["image_sha256"] and
                r["reference"] == ref["reference"] and r["group"] == ref["group"], r["id"])
    require(re.findall(r"padded_rgb_sha256 ([a-f0-9]{64})", log) ==
            [s["padded_rgb_sha256"] for s in selected], "Lanczos RGB mismatch")
    require(re.findall(r"decoding image batch 1/1, n_tokens_batch = (\d+)", log)
            == [str(meta["budget"])] * len(ids), "image batches")
    for part in ("add_text: <|im_start|>system\n" + meta["system"] + "<|im_end|>\n<|im_start|>user\n",
                 "add_text: <|vision_start|>", "add_text: <|vision_end|>",
                 "add_text: <|im_end|>\n<|im_start|>assistant\n"):
        require(log.count(part) == len(ids), "ChatML body")
    require(re.search(r"llama_context: n_ctx\s+= 2048", log), "context")
    encoder = re.search(r"mtmd_backends: using (\w+) backend", log)[1]
    offload = re.search(r"offloaded (\d+/\d+) layers to GPU", log)
    buffers = re.findall(r"sched_reserve:\s+(\w+) compute buffer size", log)
    require(buffers and (offload or buffers == ["CPU"]), "decoder backend")
    for i, r in enumerate(results):
        require(r["profile"] == name and r["cold"] == (i == 0) and
                r["image_tokens"] == meta["budget"] and r["prefix"] == 79 and r["suffix"] == 6 and
                r["cached"] == (79 if meta["cache"] and i > 1 else 0), r["image"] + " tokens")
        require(r["active"] and 0 < r["first_s"] <= r["final_s"] and
                0 <= r["decode_span_s"] <= r["generation_s"] <= r["final_s"] and
                0 < r["updates"] <= r["generated"] <= 128 and r["first_piece"].strip()
                and r["prediction"].startswith(r["first_piece"]), r["image"] + " streaming")
        require(r["peak_bytes"] > 0 and (not i or r["peak_bytes"] >= results[i-1]["peak_bytes"]),
                "peak physical footprint")
        require(r["markdown"] == markdown(normalize(r["prediction"])), r["image"] + " Markdown")
    cold, *warm = results
    matched = [r for r in warm if r["prediction"] == mac[r["image"]]["prediction"]]
    for r in matched:
        m = mac[r["image"]]
        require(m["finish_reason"] == r["finish_reason"] and m["usage"]["prompt_tokens"] == 310 and
                m["usage"]["completion_tokens"] == r["generated"] + int(r["finish_reason"] == "stop"),
                r["image"] + " inconsistent EOG or prompt")
    require(encoder == "CPU" and buffers == ["CPU"] and not offload, "non-CPU backend")
    return {"encoder": encoder, "gpu_layers": offload[1] if offload else None,
            "decoder_compute_buffers": buffers, "budget": meta["budget"], "cache": meta["cache"],
            "weights_bytes": sum(v["bytes"] for v in meta["weights"].values()),
            "peak_physical_footprint_bytes": results[-1]["peak_bytes"],
            "cold": {k: cold[k] for k in ("image", "load_s", "first_s", "final_s", "prediction")},
            "warm": performance(warm), "raw": quality(warm, refs, "prediction"),
            "markdown": quality(warm, refs, "markdown"),
            "mac_matched_including_stop": len(matched),
            "mac_different": [r["image"] for r in warm if r not in matched],
            "mac_markdown": quality([mac[r["image"]] for r in warm], refs, "markdown")}


def report(folder, scale=False):
    test = read(SOURCE)
    env = read(folder / "environment.json")
    require(env["type"].endswith(".iPad-Air-5th-generation") and env["runtime"].endswith(".iOS-27-0")
            and env["release"] == "b13083" and env["sampling"] == "greedy" and env["threads"] == 8
            and env["context"] == 2048 and env["limit"] == 128, "environment")
    memory = rows(folder / "memory.jsonl")
    require(memory and memory[0]["headroom_est_bytes"] >= 10*(1<<30) and
            all(x["pressure_level"] == 1 and not x["swap_used_bytes"] and not x["swapout_pages"] and
                x["headroom_est_bytes"] >= 5*(1<<30) for x in memory), "memory pressure")
    if not scale:
        require(read(folder / "fp16/manifest.json")["images"] ==
                read(folder / "ce-q8/manifest.json")["images"], "different inputs")
    profiles = (SCALE,) if scale else ("fp16", "ce-q8")
    return {"min_host_headroom_bytes": min(x["headroom_est_bytes"] for x in memory),
            "swapouts_delta": memory[-1]["swapout_pages"]-memory[0]["swapout_pages"],
            **{k: summarize(folder, k, test) for k in profiles}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--scale", action="store_true", help="verify the step 500 diagnostic")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    folder = args.folder or (EVIDENCE / "scale12k" if args.scale else EVIDENCE)
    summary = report(folder, args.scale)
    path = folder / "summary.json"
    if args.write:
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    require(read(path) == summary, "stored summary differs")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
