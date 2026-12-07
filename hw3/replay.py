"""Четыре варианта выдачи на сохранённых ответах ДЗ2. Запуск из любого каталога."""
import argparse
import json
import math
import re
import statistics
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "hw2/measurements"
GROUPS = ("text", "formula", "mixed")
# Разделители внутри кода, рядом с валютой или в многострочном ответе неоднозначны.
INLINE = re.compile(r"\\\(([^$\n]*?)\\\)")
DISPLAY = re.compile(r"\A\$\$([^$\n]+)\$\$\Z")
EXPRESSION = re.compile(r"[A-Za-z0-9\s.,+*/^_=(){}\[\]<>|∠°α-ωΑ-Ω∀∈⊆∪∩√−×·~→-]+")
WORD = re.compile(r"[A-Za-z]{4,}")


def markdown(answer):
    """Принимает только текст модели. Сохраняет символы внутри математической записи."""
    if any(s in answer for s in ("\n", "`", r"\$")):
        return answer
    display = DISPLAY.fullmatch(answer)
    if display and display[1].strip():
        return "$" + display[1].strip() + "$"
    if "$" in answer:
        return answer
    if r"\(" in answer or r"\)" in answer:
        spans = list(INLINE.finditer(answer))
        if (len(spans) == answer.count(r"\(") == answer.count(r"\)")
                and all(m[1].strip() for m in spans)):
            return INLINE.sub(lambda m: "$" + m[1].strip() + "$", answer)
        return answer
    if (EXPRESSION.fullmatch(answer) and any(sign in answer for sign in "=<>")
            and not WORD.search(answer)
            and all(any(c.isalnum() for c in side) for side in re.split(r"[=<>]+", answer))):
        return "$" + answer + "$"
    return answer


def normalize(value):
    return unicodedata.normalize("NFC", value.strip())


def distance(left, right):
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        previous, row = row, [i]
        for j, b in enumerate(right, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j-1] + (a != b)))
    return row[-1]


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def evaluate(rows, format_output):
    groups = {group: Counter() for group in GROUPS}
    pages = defaultdict(Counter)
    for row in rows:
        answer = normalize(row["prediction"])
        ref = normalize(row["reference"])
        raw = distance(ref, answer)
        if (raw, len(ref), answer == ref) != (row["edits"], row["characters"], row["exact"]):
            raise ValueError(row["image"])
        final = markdown(answer) if format_output else answer
        edits = distance(ref, final) if final != answer else raw
        group = groups[row["group"]]
        group.update(n=1, edits=edits, chars=len(ref), exact=(edits == 0),
                     changed=(answer != final), better=(edits < raw), worse=(edits > raw))
        page = Path(row["image"]).stem.rsplit("-", 1)[0]
        pages[page][row["group"]] += edits - raw
    return {"groups": groups, "page_edit_delta": dict(pages)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-formatting", action="store_true",
                        help="Измерить отдельно стоимость формирования Markdown на CPU")
    args = parser.parse_args()
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    by_config = defaultdict(dict)
    metrics = defaultdict(list)
    for block in ("first", "second"):
        folder = SOURCE / block
        records = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()]
        for config in ("fp16", "q8"):
            rows = [r for r in records if r["config"] == config]
            if [r["image"] for r in rows] != manifest["blocks"][block]["images"]:
                raise ValueError(f"Неверный порядок: {block}/{config}")
            for row in rows:
                key = row["image"]
                if key in by_config[config]:
                    raise ValueError(f"Повтор строки: {key}")
                by_config[config][key] = row
            metrics[config].append(json.loads((folder / f"{config}.json").read_text()))
    for config in by_config:
        if by_config[config].keys() != manifest["samples"].keys():
            raise ValueError(f"Неполный набор: {config}")
    for image, row in by_config["fp16"].items():
        other = by_config["q8"][image]
        if (row["reference"], row["group"]) != (other["reference"], other["group"]):
            raise ValueError(f"Различаются эталоны или типы: {image}")
    if args.time_formatting:
        # Нормализацию строк учитываем в замере. Чтение JSONL и подсчёт CER исключены.
        answers = [row["prediction"] for row in by_config["q8"].values()]
        for answer in answers:
            markdown(normalize(answer))
        times = []
        for answer in answers:
            repeats = []
            for _ in range(31):
                start = time.perf_counter_ns()
                markdown(normalize(answer))
                repeats.append(time.perf_counter_ns() - start)
            times.append(statistics.median(repeats))
        print(json.dumps({"rows": len(times), "repeats": 31, "median_us": statistics.median(times) / 1000,
                          "p95_us": p95(times) / 1000, "max_us": max(times) / 1000}, indent=2))
        return
    report = {}
    for config, pairs in by_config.items():
        rows = list(pairs.values())
        report[config] = {
            "plain": evaluate(rows, False), "markdown": evaluate(rows, True),
            "weights_bytes": metrics[config][0]["weights_bytes"],
            "server_peak_rss_bytes": max(m["server_peak_rss_bytes"] for m in metrics[config]),
            "ttft_p95_s": p95([r["first_s"] for r in rows]),
            "total_p95_s": p95([r["total_s"] for r in rows]),
            "outputs_over_token_budget": {
                cap: {g: sum(r["usage"]["completion_tokens"] > cap for r in rows if r["group"] == g)
                      for g in GROUPS} for cap in (32, 64, 128)
            },
        }
    files = manifest["quantization"]["files"]
    decoder = files["Qwen2-VL-2B-Instruct"]
    vision = files["mmproj-Qwen2-VL-2B-Instruct"]
    report["mixed_weight_bytes"] = {
        "q8_decoder_fp16_vision": decoder["output_bytes"] + vision["source_bytes"],
        "fp16_decoder_q8_vision": decoder["source_bytes"] + vision["output_bytes"],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
