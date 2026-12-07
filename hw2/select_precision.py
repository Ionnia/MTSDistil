"""Freeze trained GGUF precision using public dev only, before the GGUF test run."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from precision_matrix import ROOT, LLM, VISION, file_hash
from precision_report import report

PUBLIC = ROOT / "hw2/training/results"
TRAINED = ROOT / "hw2/precision/trained"


def read(path):
    return json.loads(path.read_text())


def compare(candidate, baseline):
    # Use integer counts to avoid rounding decisions at the one-point boundary.
    a, b = (run["quality"]["markdown"] for run in (candidate, baseline))
    if any((a[g]["chars"], a[g]["n"]) != (b[g]["chars"], 24) or b[g]["n"] != 24
           for g in ("text", "formula", "mixed")):
        raise ValueError("Different dev groups")
    saving = 1 - candidate["weights_bytes"] / baseline["weights_bytes"]
    edits = {g: a[g]["edits"] - b[g]["edits"] for g in ("text", "mixed")}
    exact = a["formula"]["exact"] - b["formula"]["exact"]
    return {"weight_saving": saving, "edit_delta": edits, "formula_exact_delta": exact,
            "passes_quality": exact >= 0 and all(100 * d <= a[g]["chars"] for g, d in edits.items()),
            "passes_size": 5 * candidate["weights_bytes"] <= 4 * baseline["weights_bytes"]}


def files(config):
    pair = read(TRAINED / "pairs.json")[config]
    return [f"{n}-{s}.gguf" for n, s in zip((LLM, VISION), pair, strict=True)]


def evaluate_branch(folder, branch):
    pairs = read(TRAINED / "pairs.json")
    subdir = folder / f"{branch}-dev"
    manifest = read(subdir / "manifest.json")
    if manifest["public_dev_sha256"] != file_hash(PUBLIC / "dev.jsonl") or len(manifest["samples"]) != 72:
        raise ValueError("Wrong split")
    models = dict(manifest["models"])
    source = PUBLIC / ("learning" if branch == "kd" else "full-control")
    exported = read(source / "export.json")
    f16, q8, q4, q5 = (f"{branch}-{p}" for p in ("f16", "q8", "q4", "q5"))
    for key, name in zip(("decoder", "vision"), files(f16), strict=True):
        if models[name] != exported[f"{key}-f16.gguf"]:
            raise ValueError("Not the merged F16 checkpoint")
    scores = report(subdir)[0]["measurements"]
    decisions = {q4: compare(scores[q4], scores[q8])}
    if not decisions[q4]["passes_quality"]:
        # Only open a second dev run if Q4 lost quality.
        subdir = folder / f"{branch}-dev-q5"
        extra = read(subdir / "manifest.json")
        for key in ("public_dev_sha256", "samples", "runtime_sha256", "prompt", "seed",
                    "max_tokens", "image_tokens", "pairs"):
            if extra[key] != manifest[key]:
                raise ValueError(f"Q5 protocol drift: {key}")
        for key, value in extra["models"].items():
            if models.setdefault(key, value) != value:
                raise ValueError(f"Q5 weight drift: {key}")
        evidence = ROOT / "hw2/pruning/evidence" / ("trained-full" if branch == "ce" else "trained-v28")
        for name, record in read(evidence / "trained-Q5_K_M.json")["files"].items():
            if models[name] != {"bytes": record["total_bytes"], "sha256": record["sha256"]}:
                raise ValueError(f"Q5 PTQ hash mismatch: {name}")
        scores[q5] = report(subdir)[0]["measurements"][q5]
        decisions[q5] = compare(scores[q5], scores[q8])
    compact = next((k for k, d in decisions.items() if d["passes_quality"] and d["passes_size"]), q8)
    for config in scores:
        if manifest["pairs"][config] != pairs[config]:
            raise ValueError(f"Pair mismatch: {config}")
        if sum(models[f]["bytes"] for f in files(config)) != scores[config]["weights_bytes"]:
            raise ValueError(f"Weight size mismatch: {config}")
    options = {}
    for config in sorted({q8, compact}):
        run = scores[config]
        quality = run["quality"]["markdown"]
        text = quality["text"]
        delta = text["edits"] - scores[f16]["quality"]["markdown"]["text"]["edits"]
        times = run["times"]
        checks = {"size": run["weights_bytes"] <= 2_500_000_000, "text": 100 * delta <= text["chars"],
                  "first": times["ttft_p95_s"] <= 1, "last": times["total_p95_s"] <= 2}
        options[config] = {"failed": [k for k, ok in checks.items() if not ok],
                           "exact": quality["formula"]["exact"], "text_cer": text["cer"],
                           "mixed_cer": quality["mixed"]["cer"], "weight_bytes": run["weights_bytes"],
                           "text_delta_pp": 100 * delta / text["chars"],
                           "models": {f: models[f] for f in files(config)}}
    return {"vs_q8": decisions, "compact": compact, "options": options}


def select(folder, branches):
    selection = read(PUBLIC / "learning/selection.json")
    kd = selection["winner"]
    ce = max((r for r in selection["candidates"] if r["name"] == "full-ce"), key=lambda r: r["formula_exact"])
    if ce != read(PUBLIC / "full-control/selection.json")["winner"]:
        raise ValueError("Unexpected full-depth CE control")
    if (kd["name"], kd["epoch"], kd["passed"], ce["epoch"]) != ("pruned-kd", 3, True, 3):
        raise ValueError("Unexpected HF checkpoint")
    results = {b: evaluate_branch(folder, b) for b in branches}
    options = {k: r for result in results.values() for k, r in result["options"].items()}
    chosen = min(options, key=lambda k: (bool(options[k]["failed"]), -options[k]["exact"],
                                         options[k]["mixed_cer"], options[k]["text_cer"],
                                         options[k]["weight_bytes"]))
    controls = ["fp16", "q8", "bare-q8"] + [b + "-f16" for b in branches]
    compact = [r["compact"] for r in results.values()]
    return {"checkpoint": {b: {"kd": kd, "ce": ce}[b] for b in branches},
            "public_dev_sha256": file_hash(PUBLIC / "dev.jsonl"), "branches": results,
            "selected": chosen, "models": options[chosen]["models"],
            "gguf_test_configs": list(dict.fromkeys(controls + compact + [chosen])),
            "gguf_test_size": [1260, 140], "gguf_test_cache": False,
            "hw3_dev_sizes": [[1260, 140], [896, 112]]}


def benchmark_test(folder, manifest, result):
    """Use the exact committed list without accepting a separate configuration override."""
    if file_hash(manifest) != file_hash(PUBLIC / "test.jsonl"):
        raise ValueError("Unexpected test manifest")
    test = folder / "test"
    if test.exists():
        raise FileExistsError("Test output exists; use --check for offline replay")
    subprocess.run([sys.executable, Path(__file__).with_name("precision_matrix.py"), "--out", test,
                    "--extra-pairs", TRAINED / "pairs.json", "--configs", *result["gguf_test_configs"],
                    "--test", manifest], check=True)
    subprocess.run([sys.executable, Path(__file__).with_name("precision_report.py"), test], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=TRAINED)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--test", type=Path, help="Run this test manifest once using the saved choice")
    parser.add_argument("--branch", choices=["kd", "ce"], help="Inspect one branch without freezing")
    args = parser.parse_args()
    if args.test and (args.branch or args.check):
        parser.error("Use --test separately after freezing a selection")
    if args.branch:
        print(json.dumps(evaluate_branch(args.folder, args.branch), indent=2))
        raise SystemExit()
    result = select(args.folder, ["kd", "ce"])
    target = args.folder / "selection.json"
    if args.check or args.test:
        if result != read(target):
            raise SystemExit("Saved selection differs")
    else:
        with target.open("x") as stream:
            print(json.dumps(result, ensure_ascii=False, indent=2), file=stream)
    print(result["selected"], flush=True)
    if args.test:
        benchmark_test(args.folder, args.test, result)
