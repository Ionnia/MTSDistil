"""Rebuild trained GGUF reports, verify frozen inputs and extract server startup times."""
import argparse
import gzip
import json
import re

from precision_matrix import ROOT, LLM, VISION, file_hash
from precision_report import report
from formula_spacing import audit_folder
from select_precision import TRAINED, PUBLIC, read, select


def check_run(path, split, models):
    manifest = read(path / "manifest.json")
    base = read(ROOT / "hw2/precision/dev/manifest.json")
    for key in ("runtime_sha256", "prompt", "seed", "max_tokens", "image_tokens", "base_manifest_sha256"):
        if manifest[key] != base[key]:
            raise ValueError(f"{key} drift in {path}")
    if split == "private":
        expected = read(ROOT / "hw2/precision/private/manifest.json")["samples"]
    else:
        public = PUBLIC / f"{split}.jsonl"
        if manifest[f"public_{split}_sha256"] != file_hash(public):
            raise ValueError("Unexpected public manifest")
        rows = [json.loads(line) for line in public.read_text().splitlines()]
        expected = {r["id"]: {"reference": r["reference"], "group": r["group"],
                              "image_sha256": r["sha256"]} for r in rows}
        if read(path / "page_index.json") != {r["id"]: r["page"] for r in rows}:
            raise ValueError("Page drift")
    if expected != manifest["samples"]:
        raise ValueError(f"Sample drift in {path}")
    for name, desc in manifest["models"].items():
        if models.setdefault(name, desc) != desc:
            raise ValueError(f"GGUF hash or size drift: {name}")
    summary, outputs = report(path)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in outputs).encode()
    if summary != read(path / "summary.json") or gzip.decompress((path / "formatted.jsonl.gz").read_bytes()) != data:
        raise ValueError(f"Recomputed metrics or Markdown differ in {path}")
    measurements = summary["measurements"]
    cold, headroom = {}, []
    first = manifest["blocks"]["first"]["configs"]
    for block, design in manifest["blocks"].items():
        if design["configs"] != (first if block == "first" else first[::-1]):
            raise ValueError("Unexpected order")
        for name in design["configs"]:
            folder = path / block / name
            pair = manifest["pairs"][name]
            if pair != (base["pairs"] | read(TRAINED / "pairs.json"))[name]:
                raise ValueError(f"Wrong precision {name}")
            size = sum(models[f"{n}-{s}.gguf"]["bytes"] for n, s in zip((LLM, VISION), pair, strict=True))
            run = read(folder / f"{name}.json")
            if run["weights_bytes"] != size or run["size"] != [1260, 140] or run["config"] != name:
                raise ValueError(f"Wrong GGUF pair or geometry {name}")
            log = gzip.decompress((folder / f"{name}.log.gz").read_bytes()).decode()
            match = re.search(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) .*server_run_i: model loaded", log, re.M)
            if not match or "using device MTL0" not in log:
                raise ValueError(f"Missing startup or Metal in {folder}")
            minutes, seconds, ms, us = map(int, match.groups())
            cold.setdefault(name, {})[block] = ((minutes * 60 + seconds) * 1000 + ms) + us / 1000
            samples = [json.loads(l) for p in sorted(folder.glob("memory-*.jsonl"))
                       for l in p.read_text().splitlines()]
            if len(samples) < 2 or samples[0]["headroom_est_bytes"] < (10 << 30) or any(
                    r["pressure_level"] != 1 or r["swap_used_bytes"] or r["swapout_pages"] or
                    r["headroom_est_bytes"] < (5 << 30) for r in samples):
                raise ValueError(f"Memory guard violation in {folder}")
            headroom.extend(r["headroom_est_bytes"] for r in samples)
    return measurements, {"startup_ms": cold, "min_headroom_bytes": min(headroom), "samples": len(headroom)}


def sensitivity(runs):
    # Exclude a whole source page at a time. Composite rows inherit their text page.
    results = {}
    for name, value in runs.items():
        if name[-2:] not in ("q4", "q5") or name.startswith("bare"):
            continue
        base = runs[name[:2] + "-q8"]
        for group in ("text", "mixed"):
            a, b = (r["quality"]["markdown"][group] for r in (value, base))
            delta = a["edits"] - b["edits"]
            by_page = {}
            for page, scores in value["page_quality"].items():
                if group in scores:
                    left, right = scores[group], base["page_quality"][page][group]
                    by_page[page] = 100 * (delta - left["edits"] + right["edits"]) / (a["chars"] - left["chars"])
            results.setdefault(name, {})[group] = {"delta_edits": delta, "delta_pp_excluding_page": by_page}
    return results


def cross_runtime(folder, config, source):
    # Same images in two engines, keyed by ID rather than the differing block order.
    reference = {r["id"]: r for line in (PUBLIC / "learning" / source).read_text().splitlines()
                 if (r := json.loads(line))}
    different = []
    for block in ("first", "second"):
        for line in (TRAINED / folder / block / config / "predictions.jsonl").read_text().splitlines():
            row = json.loads(line)
            hf = reference.pop(row["image"])
            if (row["reference"], row["group"]) != (hf["reference"], hf["group"]):
                raise ValueError("Different HF and GGUF inputs")
            if row["prediction"] != hf["prediction"]:
                different.append(row["image"])
    if reference:
        raise ValueError("Missing GGUF outputs for HF inputs")
    return different


def audit():
    frozen = read(TRAINED / "selection.json")
    if frozen != select(TRAINED, ["kd", "ce"]):
        raise ValueError("Frozen choice differs from dev")
    models, logs, all_runs = {}, {}, {}
    for split in ("dev", "private", "test"):
        if split == "test":
            names = [split]
        else:
            names = [f"{b}-{split}" for b in frozen["branches"]]
            if split == "dev":
                names += [f"{b}-dev-q5" for b, d in frozen["branches"].items() if len(d["vs_q8"]) == 2]
        runs = {}
        for name in names:
            measured, logs[name] = check_run(TRAINED / name, split, models)
            runs.update(measured)
        all_runs[split] = runs
    if list(all_runs["test"]) != frozen["gguf_test_configs"]:
        raise ValueError("Unregistered test configurations")
    if set(all_runs["dev"]) != set(all_runs["private"]):
        raise ValueError("Missing retrospective run")
    differences = {
        "dev_kd": cross_runtime("kd-dev", "kd-f16", "pruned-kd/dev-epoch3.jsonl"),
        "dev_ce": cross_runtime("ce-dev", "ce-f16", "full-ce/dev-epoch3.jsonl"),
        "test_base": cross_runtime("test", "fp16", "full-base-public-test.jsonl"),
        "test_kd": cross_runtime("test", "kd-f16", "selected-public-test.jsonl"),
    }
    spacing = {name: audit_folder(ROOT / "hw2" / name) for name in (
        "precision/private", "pruning/calibrated-private", "precision/trained/kd-private",
        "precision/trained/ce-private")}
    return {"logs": logs, "dev_vs_q8": sensitivity(all_runs["dev"]), "private_spacing_only": spacing,
            "different_raw_hf_gguf": differences}, all_runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result, runs = audit()
    target = TRAINED / "audit.json"
    if args.check:
        if read(target) != result:
            raise SystemExit("Stored audit differs")
    else:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for split, scores in runs.items():
        print(split)
        for config, v in scores.items():
            q, t = v["quality"]["markdown"], v["times"]
            mixed = f'{100*q["mixed"]["cer"]:.2f}%' if "mixed" in q else "—"
            print(f'| {config} | {v["weights_bytes"]/1e9:.3f} | {v["peak_rss_bytes"]/1e9:.3f} | '
                  f'{1000*t["ttft_median_s"]:.0f} / {1000*t["ttft_p95_s"]:.0f} | '
                  f'{1000*t["total_median_s"]:.0f} / {1000*t["total_p95_s"]:.0f} | '
                  f'{t["decode_tps"]:.1f} | {100*q["text"]["cer"]:.2f}% | '
                  f'{q["formula"]["exact"]}/{q["formula"]["n"]} | {mixed} |'.replace(".", ","))
