"""Independently recompute Kaggle dev/test quality, paired ablations and the checkpoint choice."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hw3"))
from replay import distance, markdown, normalize


def read(path):
    return json.loads(path.read_text())


def check_scores(preds, manifest):
    rows = [json.loads(s) for s in preds.read_text().splitlines()]
    if [r["id"] for r in rows] != [r["id"] for r in manifest]:
        raise ValueError(f"Prediction order or coverage differs: {preds}")
    counts = defaultdict(Counter)
    for r, source in zip(rows, manifest, strict=True):
        if any(
            r[k] != source[k] for k in ["id", "group", "reference", "image", "sha256"]
        ):
            raise ValueError(f'Input provenance differs: {r["id"]}')
        pred = normalize(r["prediction"])
        target = normalize(r["reference"])
        formatted = markdown(pred)
        raw_distance = distance(pred, target)
        formatted_distance = distance(formatted, target)
        if (r["formatted_prediction"], r["edits"], r["raw_edits"]) != (
            formatted,
            formatted_distance,
            raw_distance,
        ):
            raise ValueError(r["id"])
        counts[r["group"]].update(
            n=1,
            chars=len(target),
            exact=int(not formatted_distance),
            edits=formatted_distance,
            raw_edits=raw_distance,
            raw_exact=int(not raw_distance),
        )
    scores = {g: {**c, "cer": c["edits"] / c["chars"]} for g, c in counts.items()}
    saved = read(preds.with_suffix(".json"))
    if scores != saved:
        raise ValueError(f"Metrics differ: {preds}")
    return scores


def diff(a, b):
    return {
        "formula_exact_delta": b["formula"]["exact"] - a["formula"]["exact"],
        "text_edits_delta": b["text"]["edits"] - a["text"]["edits"],
        "mixed_edits_delta": b["mixed"]["edits"] - a["mixed"]["edits"],
        "text_cer_delta_pp": 100 * (b["text"]["cer"] - a["text"]["cer"]),
        "mixed_cer_delta_pp": 100 * (b["mixed"]["cer"] - a["mixed"]["cer"]),
    }


def paired_sensitivity(path, epoch):
    """Diagnose how much the tie-break depends on single dev rows."""
    ce, kd = [
        list(
            map(
                json.loads,
                (path / name / f"dev-epoch{epoch}.jsonl").read_text().splitlines(),
            )
        )
        for name in ("pruned-ce", "pruned-kd")
    ]
    report = {}
    for group in ("text", "mixed", "formula"):
        pairs = [(a, b) for a, b in zip(ce, kd, strict=True) if a["group"] == group]
        delta = {a["id"]: b["edits"] - a["edits"] for a, b in pairs}
        total = sum(delta.values())
        report[group] = {
            "kd_fewer_edits": sum(d < 0 for d in delta.values()),
            "kd_more_edits": sum(d > 0 for d in delta.values()),
            "same_edit_count": sum(d == 0 for d in delta.values()),
            "both_exact": sum(a["edits"] == b["edits"] == 0 for a, b in pairs),
            "kd_minus_ce_edits": total,
            "leave_one_out_delta_range": [
                total - max(delta.values()),
                total - min(delta.values()),
            ],
            "omissions_reversing_sign": [
                name for name, d in delta.items() if total * (total - d) < 0
            ],
        }
    return report


def manifest(path, split, tracked_name):
    source = path / f"inputs-{split}.jsonl"
    if not source.exists():
        source = path.parent / tracked_name
    if (
        source.read_bytes()
        != (Path(__file__).parent / "results" / tracked_name).read_bytes()
    ):
        raise ValueError(f"Unexpected {split} manifest")
    return [json.loads(line) for line in source.read_text().splitlines()]


def adapter_shapes(branch):
    """All Q/V language projections and fused visual QKV at this depth."""
    projections = {
        f"model.language_model.layers.{layer}.self_attn.{kind}_proj": (1536, width)
        for layer in range(28)
        for kind, width in (("q", 1536), ("v", 256))
    }
    depth = 32 if branch in ("full-ce", "full-ce-12k") else 28
    for layer in range(depth):
        projections[f"model.visual.blocks.{layer}.attn.qkv"] = (1280, 3840)
    return projections


def check_adapter_header(path, rank):
    # Safetensors stores a length-prefixed JSON header. Read only that header.
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        tensors = json.loads(stream.read(size))
    tensors.pop("__metadata__", None)
    expected = {}
    for target, (inputs, outputs) in adapter_shapes(path.parent.parent.name).items():
        prefix = f"base_model.model.{target}.lora_"
        expected[prefix + "A.weight"] = [rank, inputs]
        expected[prefix + "B.weight"] = [outputs, rank]
    if {k: t["shape"] for k, t in tensors.items()} != expected or any(
        t["dtype"] != "F32" for t in tensors.values()
    ):
        raise ValueError(f"Unexpected adapter coverage, rank or dtype: {path}")


def audit(path):
    calib = manifest(path, "calib", "calib.jsonl")
    dev = manifest(path, "dev", "dev.jsonl")
    test = manifest(path, "test", "test.jsonl")
    train = manifest(path, "train", "train-expanded.jsonl")
    ranking = read(path / "vision-ranking-native.json")
    mask = read(path / "mask.json")["vision"]
    digest = hashlib.sha256(
        (Path(__file__).parent / "results/calib.jsonl").read_bytes()
    )
    if (
        digest.hexdigest() != ranking["calib_manifest_sha256"]
        or mask != ranking["removed"]
    ):
        raise ValueError("Calibration manifest or mask mismatch")
    teacher = read(path / "teacher.json")
    if teacher["n"] != len(train) or teacher["shape"] != [225, 1536]:
        raise ValueError("Incomplete teacher features")
    runs = {}
    candidates = []
    runtime = {}
    configs = {}
    selection = read(path / "selection.json")
    replayed = []
    for branch in ("full-ce", "pruned-ce", "pruned-kd"):
        folder = path / branch
        out = {}
        for preds in sorted(folder.glob("dev-epoch*.jsonl")):
            epoch = int(preds.stem.removeprefix("dev-epoch"))
            out[epoch] = check_scores(preds, dev)
        cfg = read(folder / "config.json")
        targets = adapter_shapes(branch)
        if sorted(cfg["targets"]) != sorted(targets) or cfg["trainable"] != sum(
            cfg["rank"] * (inputs + outputs) for inputs, outputs in targets.values()
        ):
            raise ValueError(f"Unexpected trainable modules or parameter count: {branch}")
        configs[branch] = cfg
        steps = read(folder / "steps.json")
        rt = read(folder / "runtime.json")
        if (
            cfg["effective_batch"] != 16
            or cfg["seed"] != 42
            or cfg["epochs"] != 3
            or (cfg["rank"], cfg["alpha"], cfg["lr"]) != (8, 16, 1e-4)
            or cfg["mask"] != ([] if branch == "full-ce" else mask)
            or cfg["teacher_coefficient"] != (0.1 if branch == "pruned-kd" else 0)
            or rt["steps"] != len(steps)
            or not steps
            or sorted(out) != list(range(cfg["epochs"] + 1))
            or rt["median_optimizer_seconds"] != median(s["seconds"] for s in steps)
        ):
            raise ValueError(branch)
        per_epoch = len(train) // cfg["effective_batch"]
        if len(steps) != cfg["epochs"] * per_epoch:
            raise ValueError(f"Unmatched epoch lengths in {branch}")
        for i, step in enumerate(steps):
            if (
                (step["step"], step["epoch"], step["n"])
                != (i + 1, 1 + i // per_epoch, 16)
                or not all(
                    math.isfinite(step[k]) and step[k] > 0
                    for k in ("ce", "vision_grad_norm_sum", "seconds")
                )
                or not math.isfinite(step["kd"])
                or (step["kd"] <= 0 if branch == "pruned-kd" else step["kd"] != 0)
            ):
                raise ValueError(step)
        runtime[branch] = {
            **rt,
            "optimizer_steps_per_hour": 3600
            * len(steps)
            / math.fsum(s["seconds"] for s in steps),
            "min_vision_grad_norm_sum": min(s["vision_grad_norm_sum"] for s in steps),
            "min_kd": min(s["kd"] for s in steps),
        }
        best = out[0]["formula"]["exact"]
        stalled = 0
        for epoch, score in out.items():
            if epoch:
                passed = score["formula"]["exact"] > out[0]["formula"]["exact"] and all(
                    score[g]["cer"] <= out[0][g]["cer"] + 0.01
                    for g in ("text", "mixed")
                )
                if stalled >= 2:
                    raise ValueError(f"Continued past early stopping in {branch}")
                if passed and score["formula"]["exact"] > best:
                    best, stalled = score["formula"]["exact"], 0
                else:
                    stalled += 1
                replayed.append(
                    {
                        "name": branch,
                        "epoch": epoch,
                        "passed": passed,
                        "formula_exact": score["formula"]["exact"],
                        "mixed_cer": score["mixed"]["cer"],
                        "text_cer": score["text"]["cer"],
                    }
                )
                if branch == "full-ce":
                    continue
                candidates.append(
                    (
                        passed,
                        score["formula"]["exact"],
                        -score["mixed"]["cer"],
                        -score["text"]["cer"],
                        branch == "pruned-ce",
                        -epoch,
                        branch,
                        epoch,
                    )
                )
        runs[branch] = out
    if replayed != selection["candidates"]:
        raise ValueError("Dev scores or promotion decisions differ")
    if configs["pruned-kd"] != {**configs["pruned-ce"], "teacher_coefficient": 0.1}:
        raise ValueError("Student configurations differ beyond distillation")
    for key in ("base_revision", "epochs", "weight_decay", "grad_checkpointing"):
        if configs["full-ce"][key] != configs["pruned-ce"][key]:
            raise ValueError(f"Full and compact controls differ in {key}")
    if (path / "pruned-ce/dev-epoch0.jsonl").read_bytes() != (
        path / "pruned-kd/dev-epoch0.jsonl"
    ).read_bytes():
        raise ValueError("Different untreated student predictions")
    c = max(candidates)
    recorded = selection["winner"]
    if recorded not in replayed or (recorded["name"], recorded["epoch"]) != c[-2:]:
        raise ValueError("Checkpoint selection mismatch")
    common = sorted((set(runs["pruned-ce"]) & set(runs["pruned-kd"])) - {0})
    result = {
        "examples": len(train),
        "calib": len(calib),
        "dev": len(dev),
        "test": len(test),
        "winner": recorded,
        "runtime": runtime,
        "bare_vs_full": diff(runs["full-ce"][0], runs["pruned-ce"][0]),
        "supervised_recovery": {
            str(i): diff(runs["pruned-ce"][0], runs["pruned-ce"][i])
            for i in sorted(runs["pruned-ce"])
            if i
        },
        "kd_vs_ce_equal_epoch": {
            str(i): diff(runs["pruned-ce"][i], runs["pruned-kd"][i]) for i in common
        },
        "kd_vs_ce_final_epoch_sensitivity": paired_sensitivity(path, common[-1]),
        "quality": runs,
        "public_test": {},
    }
    for name in ("full-base", "selected"):
        result["public_test"][name] = check_scores(
            path / (name + "-public-test.jsonl"), test
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", type=Path)
    parser.add_argument(
        "--verify-original-adapters",
        action="store_true",
        help="Check a download of the original run against the recorded hashes.",
    )
    args = parser.parse_args()
    if args.verify_original_adapters:
        adapters = read(Path(__file__).parent / "results/learning/adapters-sha256.json")
        expected = {
            f"{branch}/adapter-epoch{epoch}/{name}"
            for branch in ("full-ce", "pruned-ce", "pruned-kd")
            for epoch in range(1, 4)
            for name in ("adapter_config.json", "adapter_model.safetensors")
        }
        if adapters.keys() != expected:
            raise ValueError("Incomplete adapter inventory")
        for name, info in adapters.items():
            content = (args.metrics / name).read_bytes()
            if (
                len(content) != info["bytes"]
                or hashlib.sha256(content).hexdigest() != info["sha256"]
            ):
                raise ValueError(f"Adapter mismatch: {name}")
            if name.endswith(".safetensors"):
                check_adapter_header(args.metrics / name, rank=8)
    print(json.dumps(audit(args.metrics), ensure_ascii=False, indent=2))
