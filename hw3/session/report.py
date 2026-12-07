"""Rebuild session metrics using only tracked files. Inspect one slot per request."""
import argparse
import gzip
import hashlib
import json
import re
import statistics
from pathlib import Path

from measure import F16, HERE, ROOT, SOURCE, TRAINED, design, file_hash, load_data, ocr, read, weights, write_json
from analyze import time_metrics
from replay import distance, evaluate, markdown, normalize, p95


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(ok, source):
    if not ok:
        raise ValueError(f"Evidence mismatch: {source}")


def check_task(chunk, row, visual, reuse, source):
    usage = row["usage"]
    length = usage["completion_tokens"]
    prompt = visual + 85
    cached = 79 if reuse else 0
    require(usage["prompt_tokens_details"]["cached_tokens"] == cached and
            usage["prompt_tokens"] == prompt and usage["total_tokens"] == prompt + length, source)
    # An uncached task first clears the slot, then reaches the same prefix length
    # through prefill. Checking just the last '79' would report false hits.
    reset = re.findall(r"cached n_tokens = (\d+), memory_seq_rm \[(\d+), end\)", chunk)
    require(reset == ([("79", "79")] if reuse else [("0", "0"), ("79", "79")]), source)
    require(f"new prompt, n_ctx_slot = 2048, n_keep = 0, task.n_tokens = {prompt}\n" in chunk and
            chunk.count("encoding mtmd batch from idx = 79, n_chunks = 1") == 1 and
            re.findall(r"decoding image batch 1/1, n_tokens_batch = (\d+)", chunk) == [str(visual)] and
            f"tokens: text = 85, total = {prompt}\n" in chunk, source)
    prefill = re.findall(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", chunk)
    decode = re.findall(r"\|\s+eval time =\s*([\d.]+) ms /\s*(\d+) tokens", chunk)
    require(len(prefill) == len(decode) == 1 and int(prefill[0][1]) == prompt - cached and
            int(decode[0][1]) == length and 1 <= length <= 128, source)
    row.update(decode_ms=float(decode[0][0]), prefill_ms=float(prefill[0][0]))


def block_data(folder, split, block, config, expected, manifest, pages, chosen=None):
    rows = lines(folder / "predictions.jsonl")
    meta = read(folder / "run.json")
    visual = int(config.split("-")[-2])
    if chosen is None:
        chosen = weights(manifest, config)
    args = meta["args"]
    require([r["image"] for r in rows] == expected and
            (meta["config"], meta["split"], meta["block"]) == (config, split, block) and
            all(meta[k] == manifest[k] for k in ("runtime_sha256", "prompt")) and
            meta["size"] == list(ocr.LARGE if visual == 225 else ocr.SMALL) and
            meta["models"] == chosen and [Path(args[i]).name for i in (2, 4)] == sorted(chosen) and
            args[9:] == ["-np", "1", "-c", "2048", "--offline", "--no-webui", "--cors-origins",
                          "localhost", "-lv", "4", "-ngl", "99", "--cache-ram", "0",
                          "--image-min-tokens", str(visual), "--image-max-tokens", str(visual)], folder)
    memory = lines(folder / "memory.jsonl")
    require(len(memory) >= 2 and memory[0]["headroom_est_bytes"] >= 10 << 30 and
            all(m["pressure_level"] == 1 and m["headroom_est_bytes"] >= 5 << 30 and
                m["swap_used_bytes"] == m["swapout_pages"] == 0 for m in memory), folder)
    log = gzip.decompress((folder / "server.log.gz").read_bytes()).decode()
    require("mtmd_backends: using MTL0 backend" in log and "offloaded 29/29 layers to GPU" in log
            and "MTL0 (Apple M4 Pro)" in log and log.count("temp = 0.000") == len(rows) + 1, folder)
    tasks = log.split("processing task, is_child = 0")[1:]
    require(len(tasks) == len(rows) + 1 and meta["warmup"]["usage"]["completion_tokens"] == 2, folder)
    check_task(tasks[0], meta["warmup"], visual, False, folder)
    for i, (row, chunk) in enumerate(zip(rows, tasks[1:], strict=True)):
        key = row["image"]
        sample = manifest["samples"][key]
        reuse = i > 0 and config.endswith("-on")
        check_task(chunk, row, visual, reuse, (folder, key))
        require(row["page"] == pages[key] and row["group"] == sample["group"] and
                row["reference"] == sample["reference"] and row["cache_prompt"] == reuse and
                0 < row["prepare_s"] <= (row["first_s"] or row["sse_s"]) <= row["sse_s"] <= row["total_s"]
                and row["finish_reason"] in ("stop", "length"), (folder, key))
        ref, pred = normalize(row["reference"]), normalize(row["prediction"])
        require(markdown(pred) == row["markdown"] and bool(pred) == bool(row["first_s"]), key)
        row.update(edits=distance(ref, pred), characters=len(ref), exact=ref == pred)
    cold = meta["startup_s"] + meta["warmup"]["total_s"]
    detail = {"n": len(rows), "startup_s": meta["startup_s"], "warmup_s": meta["warmup"]["total_s"],
              "first_request_ttft_s": rows[0]["first_s"], "first_request_total_s": rows[0]["total_s"],
              "cold_to_first_text_s": cold + rows[0]["first_s"],
              "amortized_s": (cold + sum(r["total_s"] for r in rows)) / len(rows),
              "peak_rss_bytes": meta["server_peak_rss_bytes"],
              "min_headroom_bytes": min(m["headroom_est_bytes"] for m in memory),
              "from": memory[0]["time"], "to": memory[-1]["time"]}
    return rows, detail, sum(v["bytes"] for v in chosen.values())


def metrics(rows):
    prep = [r["prepare_s"] for r in rows]
    return {"n": len(rows), **time_metrics(rows), "prepare_median_s": statistics.median(prep),
            "prepare_p95_s": p95(prep), "prefill_median_ms": statistics.median(r["prefill_ms"] for r in rows),
            "prefix_hits": sum(r["usage"]["prompt_tokens_details"]["cached_tokens"] == 79 for r in rows)}


def compare_hw2(split, config, rows):
    """Report answer drift from the earlier uncached 225-token run by image."""
    old = "fp16" if config == F16 else ("ce-f16" if config.startswith("ce-f16-") else "ce-q8")
    folder = TRAINED / SOURCE[split]
    previous = {}
    for block in ("first", "second"):
        source = folder / block / old / "predictions.jsonl"
        if split == "retro" and config == F16:
            source = TRAINED.parents[1] / "measurements" / block / "predictions.jsonl"
        for row in lines(source):
            if row["config"] == old:
                previous[row["image"]] = row["prediction"]
    require(set(previous) == {r["image"] for r in rows}, folder)
    return [r["image"] for r in rows if previous[r["image"]] != r["prediction"]]


def paired_gains(out, split, config, block):
    """Keep both orders and the control distinct. Neither first request has a hit."""
    root = out / split / block
    off = lines(root / config.replace("-on", "-off") / "predictions.jsonl")
    on = lines(root / config / "predictions.jsonl")
    require([r["image"] for r in off] == [r["image"] for r in on], root)
    pairs = list(zip(off[1:], on[1:], strict=True))
    gain = [a["first_s"] - b["first_s"] for a, b in pairs if a["first_s"] and b["first_s"]]
    return {"n": len(gain), "faster": sum(g > 0 for g in gain),
            "median_ttft_saved_s": statistics.median(gain),
            "median_total_saved_s": statistics.median(a["total_s"] - b["total_s"] for a, b in pairs)}


def check_images(split, manifest, inputs):
    public = ROOT / f".local/hw-public-expanded/{split}.jsonl" if split != "retro" else None
    if public:
        require(file_hash(public) == manifest[f"public_{split}_sha256"], public)
    data = load_data(public, split)
    require(set(data) == set(manifest["samples"]), split)
    for name, (path, _, group, ref) in data.items():
        sample = manifest["samples"][name]
        require((file_hash(path), group, ref) == (sample["image_sha256"], sample["group"], sample["reference"]), name)
    for (visual, name), expected in inputs.items():
        size = ocr.LARGE if visual == "225" else ocr.SMALL
        url = ocr.image_url(data[name][0], size)
        require(hashlib.sha256(url.encode()).hexdigest() == expected, (visual, name))
    print(f"{split}: {len(inputs)} distinct preprocessed images verified")


def summarize(out, split, final, images=False):
    manifest, blocks = design(split, final)
    pages = read(TRAINED / SOURCE[split] / "page_index.json") if split != "retro" else {
        k: Path(k).stem.rsplit("-", 1)[0] for k in manifest["samples"]}
    report, primary, repeated, inputs = {}, {}, {}, {}
    for config in blocks["first"]["configs"]:
        data, sessions = {}, {}
        for block, spec in blocks.items():
            data[block], sessions[block], size = block_data(
                out / split / block / config, split, block, config, spec["images"], manifest, pages)
            for row in data[block]:
                key = (config.split("-")[-2], row["image"])
                require(inputs.setdefault(key, row["data_url_sha256"]) == row["data_url_sha256"], key)
        rows = data["first"] + data["second"]
        require(len({r["data_url_sha256"] for r in rows}) == len(rows) == len(manifest["samples"]) and
                {r["image"] for r in rows} == set(manifest["samples"]), config)
        primary[config] = [r["prediction"] for r in rows]
        quality = {}
        for stage in ("raw", "markdown"):
            groups = evaluate(rows, stage == "markdown")["groups"]
            quality[stage] = {g: {**v, "cer": v["edits"] / v["chars"]}
                              for g, v in groups.items() if v["chars"]}
        report[config] = {"weights_bytes": size, "sessions": sessions,
                          "peak_rss_bytes": max(sessions[b]["peak_rss_bytes"] for b in ("first", "second")),
                          "quality": quality, "all": metrics(rows),
                          "subsequent": metrics(data["first"][1:] + data["second"][1:])}
        if "225" in config:
            report[config]["changed_vs_hw2_225_off"] = compare_hw2(split, config, rows)
        if "repeat" in data:
            repeated[config] = [r["prediction"] for r in data["repeat"]]
            report[config]["repeat"] = metrics(data["repeat"])
            report[config]["repeat"]["identical"] = sum(a["prediction"] == b["prediction"]
                for a, b in zip(data["first"], data["repeat"], strict=True))
    last = 0
    for block, spec in blocks.items():
        for config in spec["configs"]:
            session = report[config]["sessions"][block]
            require(last <= session["from"] < session["to"], (block, config))
            last = session["to"]
    for config in report:
        if config.endswith("-on"):
            other = config.replace("-on", "-off")
            if other in report:
                report[config]["subsequent_vs_off"] = {
                    block: paired_gains(out, split, config, block) for block in blocks}
                report[config]["changed_vs_off"] = sum(a != b for a, b in zip(
                    primary[config], primary[other], strict=True))
                if repeated:
                    report[config]["repeat"]["changed_vs_off"] = sum(a != b for a, b in zip(
                        repeated[config], repeated[other], strict=True))
    if images:
        check_images(split, manifest, inputs)
    return report


def choose(dev):
    def compare(name, base, cache=False):
        a, b = dev[name], dev[base]
        qa, qb = a["quality"]["markdown"], b["quality"]["markdown"]
        tests = {"formula": qa["formula"]["exact"] >= qb["formula"]["exact"],
                 "text": qa["text"]["cer"] - qb["text"]["cer"] <= .01,
                 "mixed": qa["mixed"]["cer"] - qb["mixed"]["cer"] <= .01,
                 "faster": a["all"]["ttft_p95_s"] < b["all"]["ttft_p95_s"],
                 "faster_repeat": a["repeat"]["ttft_p95_s"] < b["repeat"]["ttft_p95_s"]}
        if cache:
            tests["identical"] = a["changed_vs_off"] == a["repeat"]["changed_vs_off"] == 0
        return dict(candidate=name, baseline=base, tests=tests, selected=name if all(tests.values()) else base)

    resolution = compare("128-off", "225-off")
    base = resolution["selected"]
    cache = compare(base.replace("-off", "-on"), base, True)
    return {"resolution": resolution, "cache": cache, "selected": cache["selected"]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE)
    cli.add_argument("--dev-only", action="store_true")
    cli.add_argument("--images", action="store_true", help="Also reprocess and hash local source images")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()

    def save(path, data):
        if args.check:
            require(read(path) == data, path)
        else:
            write_json(path, data)

    dev = summarize(args.out, "dev", None, args.images)
    save(args.out / "dev/summary.json", dev)
    selection = choose(dev)
    save(args.out / "selection.json", selection)
    print(selection)
    if not args.dev_only:
        end_dev = max(v["sessions"]["repeat"]["to"] for v in dev.values())
        for split in ("test", "retro"):
            result = summarize(args.out, split, selection["selected"], args.images)
            require(end_dev < min(v["sessions"]["first"]["from"] for v in result.values()), split)
            save(args.out / split / "summary.json", result)
            print(split, list(result))


if __name__ == "__main__":
    main()
