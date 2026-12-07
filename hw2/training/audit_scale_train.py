"""Replay 12k schedule, dev selection and test metrics. Optionally check downloaded weights."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics

from audit_training import adapter_shapes, check_adapter_header, check_scores, read
from scale_policy import BRANCH, CHECKS, WEIGHTS, WARM, plan, rate, select, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "scale12k"
DEST = ROOT / BRANCH


def require(ok, what):
    if not ok:
        raise ValueError(what)


def check_data():
    files = read(ROOT / "provenance.json")["manifests"]
    data = {}
    for name, digest in files.items():
        folder = (
            ROOT.parent if name in {"calib.jsonl", "dev.jsonl", "test.jsonl"} else ROOT
        )
        path = folder / name
        require(sha(path) == digest, path)
        if path.suffix == ".jsonl":
            data[path.stem] = [
                json.loads(line) for line in path.read_text().splitlines()
            ]
    return data


def check_sessions(trace, world, status, prior):
    """Each status records one session, whereas steps.json spans the entire lineage."""
    begin = 0
    sessions = []
    for end, path in prior:
        require(end in CHECKS[1:] and begin <= end, "resume step")
        previous = read(path / "status.json")
        require(previous["exit_code"] != 0 and previous["resumable"], "prior status")
        require(
            read(path / "provenance.json") == read(ROOT / "provenance.json"),
            "prior data",
        )
        require(read(path / BRANCH / "steps.json")[:end] == trace[:end], "prior trace")
        for name in (f"replicas-{end}.json", f"dev-{end}.json"):
            require(read(path / BRANCH / name) == read(DEST / name), "prior checkpoint")
        sessions.append((begin, end, previous))
        begin = end
    require(status["exit_code"] == 0, "final status")
    sessions.append((begin, len(trace), status))
    durations = []
    for begin, end, run in sessions:
        seconds = run["end"] - run["start"]
        require(
            len(run["devices"]) >= world
            and math.isfinite(seconds)
            and seconds >= sum(r["seconds"] for r in trace[begin:end]),
            f"Kaggle status for steps {begin + 1} through {end}",
        )
        durations.append(seconds)
    return dict(
        worker_s=sum(durations),
        session_seconds=durations,
        resume_steps=[step for step, _ in prior],
    )


def check_train(data, prior):
    old = read(ROOT.parent / "learning/adapters-sha256.json")
    for name, digest in WARM.items():
        require(old["full-ce/adapter-epoch3/" + name]["sha256"] == digest, name)
    config = read(DEST / "config.json")
    require(
        config["initial_adapter"] == WARM and config["weights"] == WEIGHTS,
        "initialization",
    )
    require(
        config["checks"] == list(CHECKS)
        and config["global_batch"] == 16
        and config["micro_batch"] == 4
        and config["shuffle_seed"] == 43,
        "schedule",
    )
    require(
        config["mask"] == []
        and sorted(config["targets"]) == sorted(adapter_shapes("full-ce"))
        and (config["trainable"], config["rank"], config["alpha"]) == (2400256, 8, 16),
        "LoRA coverage",
    )
    require(
        abs(config["calib_ce_hf"] - config["calib_ce_answer_only"]) <= 0.01, "CE parity"
    )
    world = config["world_size"]
    hashes = [config["initial_digests"]] + [
        read(DEST / f"replicas-{step}.json") for step in CHECKS[1:]
    ]
    require(
        all(len(v) == world and len(set(v)) == 1 for v in hashes)
        and len({v[0] for v in hashes}) == len(hashes),
        "Replica identity and changes",
    )
    trace = read(DEST / "steps.json")
    for step, (record, expected) in enumerate(
        zip(trace, plan(data["train"]), strict=True), 1
    ):
        require(
            record["step"] == step
            and record["n"] == 16
            and record["ids"] == [r["id"] for r in expected],
            step,
        )
        require(
            0 <= record["retries"] < 5
            and math.isclose(record["lr"], rate(step), rel_tol=1e-13),
            step,
        )
        for field in (
            "seconds",
            "weighted_ce",
            "norm",
            "clipped_vision_grad_norm_sum",
            "scale_start",
            "scale_end",
        ):
            require(record[field] > 0 and math.isfinite(record[field]), (field, step))
    rt = read(DEST / "runtime.json")
    times = [r["seconds"] for r in trace]
    require(
        len(trace) == rt["steps"] == 750 and len(rt["devices"]) == world,
        "steps and devices",
    )
    require(
        math.isclose(sum(times), rt["total_step_seconds"])
        and statistics.median(times) == rt["median_step_seconds"],
        "timing",
    )
    status = read(ROOT / "status.json")
    return dict(
        steps=len(trace),
        lines=sum(r["n"] for r in trace),
        replicas=world,
        retried_microbatch_groups=sum(r["retries"] for r in trace),
        min_visual_gradient=min(r["clipped_vision_grad_norm_sum"] for r in trace),
        median_step_s=statistics.median(times),
        optimizer_s=sum(times),
        **check_sessions(trace, world, status, prior),
    )


def exposure(data, step):
    """Count each source once, even when encountered in both a single and a mixed row."""
    earlier = ROOT.parent / "train-expanded.jsonl"
    previous = {json.loads(line)["id"] for line in earlier.read_text().splitlines()}
    groups = {r["id"]: r["group"] for r in data["train"]}
    rows = [r for batch in plan(data["train"])[:step] for r in batch]
    sources = {key for r in rows for key in r.get("component_ids", [r["id"]])}
    require(all(groups[key] in {"text", "formula"} for key in sources), "mixed sources")
    return dict(
        rows=Counter(r["group"] for r in rows),
        distinct=Counter(groups[key] for key in sorted(sources)),
        repeats=Counter(groups[key] for key in sorted(sources & previous)),
        new=Counter(groups[key] for key in sorted(sources - previous)),
    )


def check_export(winner, weights):
    manifest = read(ROOT / "adapters-sha256.json")
    stem = ROOT / "fingerprint/hf-scale12k"
    probe = read(stem.with_suffix(".json"))
    require(
        probe["selected"] == winner
        and sha(stem.with_suffix(".npz")) == probe["sha256"],
        "HF fingerprint",
    )
    previous = read(ROOT.parent / "fingerprint/hf-full.json")
    for field in (
        "revision",
        "source_sha256",
        "padded_pixels_sha256",
        "teacher_forced_token",
        "raw_prompt",
        "shape",
    ):
        require(probe[field] == previous[field], field)
    key = f"{BRANCH}/adapter-epoch{winner['epoch']}/adapter_model.safetensors"
    require(
        len(manifest) == 6 and manifest[key]["sha256"] == probe["adapter_sha256"],
        "selected PEFT weights",
    )
    exports = read(ROOT / "export.json")
    require(set(exports) == {"decoder-f16.gguf", "vision-f16.gguf"}, "GGUF components")
    if weights:
        for name, record in {
            **manifest,
            **{"export/" + k: v for k, v in exports.items()},
        }.items():
            path = weights / name
            require(
                path.stat().st_size == record["bytes"]
                and sha(path) == record["sha256"],
                name,
            )
            if path.suffix == ".safetensors":
                check_adapter_header(path, 8)
    return {
        "verified_weights": bool(weights),
        "adapter": probe["adapter_sha256"],
        "merge": probe["fp16_merge"],
    }


def audit(weights=None, prior=()):
    data = check_data()
    report = check_train(data, prior)
    dev = {
        step: check_scores(DEST / f"dev-{step}.jsonl", data["dev"] + data["dev-extra"])
        for step in CHECKS
    }
    selection = select(dev)
    require(selection == read(ROOT / "selection.json"), "dev winner")
    report["selection"] = selection
    report["exposure"] = {str(step): exposure(data, step) for step in CHECKS[1:]}
    report["export"] = check_export(selection["winner"], weights)
    for split in ("test", "test-extra"):
        report[split] = check_scores(DEST / f"selected-{split}.jsonl", data[split])
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path)
    cli.add_argument(
        "--prior-metrics",
        nargs=2,
        action="append",
        default=[],
        metavar=("STEP", "DIR"),
        help="Restored step and previous metrics directory, in chronological order",
    )
    args = cli.parse_args()
    prior = [(int(step), Path(path)) for step, path in args.prior_metrics]
    print(json.dumps(audit(args.weights, prior), indent=2))
