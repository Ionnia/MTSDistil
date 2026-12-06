"""Пересчитать таблицы ДЗ2 по сохранённым ответам и таймингам llama.cpp."""
import argparse
import gzip
import json
import math
import re
import statistics
from pathlib import Path

from benchmark import ocr, write_json


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def quality(rows):
    edits = sum(r["edits"] for r in rows)
    chars = sum(r["characters"] for r in rows)
    return {"n": len(rows), "exact": sum(r["exact"] for r in rows),
            "edits": edits, "chars": chars, "cer": edits / chars}


def time_metrics(rows):
    first = [r["first_s"] for r in rows if r["first_s"] is not None]
    total = [r["total_s"] for r in rows]
    # llama.cpp учитывает первый сгенерированный токен в prefill. Для остальных
    # складываем время и число шагов decode по всем запросам, исключая прогрев.
    decode_s = sum(r["decode_ms"] for r in rows) / 1000
    steps = sum(max(0, r["usage"]["completion_tokens"] - 1) for r in rows)
    return {"ttft_median_s": statistics.median(first), "ttft_p95_s": p95(first),
            "total_median_s": statistics.median(total), "total_p95_s": p95(total),
            "within_both": sum(r["first_s"] is not None and r["first_s"] <= 1 and r["total_s"] <= 2 for r in rows),
            "empty": sum(not r["prediction"].strip() for r in rows),
            "truncated": sum(r["finish_reason"] == "length" for r in rows),
            "decode_steps": steps, "decode_s": decode_s, "decode_tps": steps / decode_s,
            "output_tokens": sum(r["usage"]["completion_tokens"] for r in rows)}


def read_block(folder, config, expected_images):
    rows = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["config"] == config]
    if [r["image"] for r in rows] != expected_images:
        raise ValueError(f"Неполный набор или изменился порядок: {folder}/{config}")
    with gzip.open(folder / f"{config}.log.gz", "rt") as stream:
        log = stream.read()
    counts = re.findall(r"decoding image batch 1/1, n_tokens_batch = (\d+)", log)
    if counts != ["225"] * (1 + len(rows)):
        raise ValueError("Число визуальных токенов отличается от 225")
    timings = re.findall(r"\|\s+eval time =\s*([\d.]+) ms /\s*(\d+) tokens", log)
    for row, (elapsed, count) in zip(rows, timings[1:], strict=True):
        if int(count) != row["usage"]["completion_tokens"] or row["usage"]["prompt_tokens_details"]["cached_tokens"]:
            raise ValueError("Число выходных токенов или попадание в кэш")
        row["decode_ms"] = float(elapsed)
        ref, pred = ocr.normalize(row["reference"]), ocr.normalize(row["prediction"])
        if (row["edits"], row["characters"], row["exact"]) != (ocr.distance(ref, pred), len(ref), ref == pred):
            raise ValueError(f"Метрики не совпали: {row['image']}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.folder / "manifest.json").read_text())
    report = {}
    for config in ["fp16", "q8"]:
        blocks, server = {}, {}
        for block, design in manifest["blocks"].items():
            blocks[block] = read_block(args.folder / block, config, design["images"])
            server[block] = json.loads((args.folder / block / f"{config}.json").read_text())
        rows = blocks["first"] + blocks["second"]
        by_image = {r["image"]: r for r in rows}
        if len(by_image) != len(rows) or by_image.keys() != manifest["samples"].keys():
            raise ValueError("Нарушено покрытие основных измерений")
        quality_by_type = {group: quality([r for r in rows if r["group"] == group])
                           for group in ["text", "formula", "mixed"]}
        pages = sorted({Path(r["image"]).stem.rsplit("-", 1)[0] for r in rows})
        by_page = {}
        for page in pages:
            page_rows = [r for r in rows if Path(r["image"]).stem.rsplit("-", 1)[0] == page]
            by_page[page] = {group: quality([r for r in page_rows if r["group"] == group])
                             for group in quality_by_type}
        replicate = blocks["repeat"]
        original = [by_image[r["image"]] for r in replicate]
        report[config] = {
            "quality": quality_by_type, "page_quality": by_page, "speed": time_metrics(rows),
            "peak_rss_bytes": max(server[b]["server_peak_rss_bytes"] for b in ["first", "second"]),
            "weights_bytes": server["first"]["weights_bytes"],
            "repeat": {"n": len(replicate),
                       "same_predictions": sum(a["prediction"] == b["prediction"] for a, b in zip(original, replicate)),
                       "original": time_metrics(original), "repeat": time_metrics(replicate)},
        }
    write_json(args.folder / "summary.json", report)


if __name__ == "__main__":
    main()
