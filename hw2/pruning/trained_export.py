"""Verify merged V28 KD or full CE and quantize only its F16 GGUFs."""

import argparse
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps

import cross_runtime
from export_gguf import DEPTH_KEYS, PREFIXES, depth, library, opened, payload, tensor_table
from gguf_inventory import inventory
from native_parity import DECODER, FLOAT, ROOT, VISION, run
from quantize import MODELS, QUANTIZER, file_hash

EVIDENCE = Path(__file__).with_name("evidence")
RESULTS = ROOT / "hw2/training/results"
SOURCE = ROOT / ".local/kaggle-ocr-learning-v1/weights/export"
FULL_SOURCE = ROOT / ".local/kaggle-ocr-full-v1/weights/export"
STEMS = {"decoder": "Qwen2-VL-2B-Instruct", "vision": "mmproj-Qwen2-VL-2B-Instruct"}


def read(path):
    return json.loads(path.read_text())


def save(path, report):
    path.write_text(json.dumps(report, indent=2) + "\n")


def archive_log(source, destination):
    data = source.read_bytes().replace(str(ROOT).encode(), b".")
    destination.write_bytes(gzip.compress(data, mtime=0))


@dataclass(frozen=True)
class Export:
    suffix: str
    source: Path
    metrics: Path
    fingerprint_name: str

    @property
    def full(self):
        return self.suffix != "v28"

    @property
    def adapters(self):
        folder = self.metrics if self.suffix == "scale12k" else RESULTS / "learning"
        return folder / "adapters-sha256.json"

    def model(self, component, precision):
        return MODELS / f"{STEMS[component]}-{precision}-trained-{self.suffix}.gguf"


KD = Export("v28", SOURCE, RESULTS / "learning", "trained")
CE = Export("full", FULL_SOURCE, RESULTS / "full-control", "full")
SCALE = Export("scale12k", ROOT / ".local/kaggle-ocr-scale12k-v1/weights/export",
               RESULTS / "scale12k", "scale12k")


def add_experiment(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--full", dest="experiment", action="store_const", const=CE)
    group.add_argument("--scale12k", dest="experiment", action="store_const", const=SCALE)
    parser.set_defaults(experiment=KD)


def block_count(component, full):
    return 32 if full and component == "vision" else 28


def table(component, path, full):
    lib = library()
    with opened(lib, path) as (ctx, _):
        data = tensor_table(lib, ctx)
        n = depth(lib, ctx, DEPTH_KEYS[component])
        prefix = PREFIXES[component]
        ids = {int(name[len(prefix) :].split(".")[0]) for name in data if name.startswith(prefix)}
        if (
            n != block_count(component, full)
            or ids != set(range(n))
            or len(data) != lib.gguf_get_n_tensors(ctx)
        ):
            raise ValueError(f"Unexpected topology in {path}")
        return data


def reference_table(component, full):
    projector = VISION if full else FLOAT / "vision-cal-v28.gguf"
    original = DECODER if component == "decoder" else projector
    ref = table(component, original, full)
    # The older base projector names fc1 ffn_down, b13083 exports it as ffn_up.
    if component == "vision":
        ref = {
            k.replace(".ffn_down.", ".fc1.").replace(".ffn_up.", ".ffn_down.").replace(".fc1.", ".ffn_up."): v
            for k, v in ref.items()
        }
    return original, ref


def check_merge(component, merged, full):
    """Compare every tensor to the same model before training."""
    original, ref = reference_table(component, full)
    n = block_count(component, full)
    new = table(component, merged, full)
    if ref.keys() != new.keys():
        raise ValueError("Tensor names differ")
    projections = "qv" if component == "decoder" else "qkv"
    targets = {f"{PREFIXES[component]}{i}.attn_{p}.weight" for i in range(n) for p in projections}
    changed, rounded = set(), {}
    with original.open("rb") as left, merged.open("rb") as right:
        for name, (offset, size, typ) in ref.items():
            if (size, typ) != new[name][1:]:
                raise ValueError(f"Unexpected type or size for {name}")
            if payload(left, offset, size) != payload(right, new[name][0], size):
                # HF loads all frozen BF16 weights as F16 before conversion. A
                # tiny norm/bias may lose low bits even if GGUF stores it as F32.
                if typ == 0 and size <= 1024 * 1024 and name not in targets:
                    a = np.fromfile(original, dtype="<f4", offset=offset, count=size // 4)
                    b = np.fromfile(merged, dtype="<f4", offset=new[name][0], count=size // 4)
                    if np.array_equal(a.astype("<f2").astype("<f4"), b):
                        rounded[name] = {"n": int(np.sum(a != b)), "max_abs": float(np.max(np.abs(a - b)))}
                        continue
                changed.add(name)
    if targets != changed:
        raise ValueError(f"Unexpected change set: {sorted(targets ^ changed)}")
    return {
        "reference_sha256": file_hash(original),
        "block_count": n,
        "tensors": len(ref),
        "changed_projections": list(projections),
        "changed_weights": len(changed),
        "frozen_identical": len(ref) - len(changed) - len(rounded),
        "frozen_exact_after_fp16_roundtrip": rounded,
    }


def fingerprint(exp):
    base = RESULTS / "fingerprint/hf-base.npz"
    folder = exp.metrics / "fingerprint" if exp == SCALE else base.parent
    candidate = folder / f"hf-{exp.fingerprint_name}.npz"
    meta = read(candidate.with_suffix(".json"))
    selection = exp.metrics / "selection.json"
    if meta["selected"] != read(selection)["winner"]:
        raise ValueError("HF fingerprint and selected student differ")
    for path in (base, candidate):
        if file_hash(path) != read(path.with_suffix(".json"))["sha256"]:
            raise ValueError("HF fingerprint digest mismatch")
    if exp == SCALE:
        winner = meta["selected"]
        key = f"{winner['name']}/adapter-epoch{winner['epoch']}/adapter_model.safetensors"
        if meta["adapter_sha256"] != read(exp.adapters)[key]["sha256"]:
            raise ValueError("HF fingerprint and adapter differ")
        original = read(base.with_suffix(".json"))
        for field in ("raw_prompt", "source_sha256", "padded_pixels_sha256", "revision"):
            if meta[field] != original[field]:
                raise ValueError(f"Different calibration input: {field}")
    return meta, candidate


def verify(work, sources, exp):
    meta, _ = fingerprint(exp)
    source = ROOT / ".local/hw-public/calib/formula" / meta["source_png"]
    if file_hash(source) != meta["source_sha256"]:
        raise ValueError("Wrong calibration image")
    image = work / "calibration.png"
    with Image.open(source) as im:
        padded = ImageOps.pad(im.convert("RGB"), (1260, 140), Image.Resampling.LANCZOS, color="white")
        if hashlib.sha256(padded.tobytes()).hexdigest() != meta["padded_pixels_sha256"]:
            raise ValueError("RGB pixels differ from HF input")
        padded.save(image)
    checks = {c: check_merge(c, path, exp.full) for c, path in sources.items()}
    save(work / "trained-tensors.json", checks)
    prefix = run(
        ROOT / ".local/pruning/probe",
        work / "native-trained-f16",
        image,
        sources["decoder"],
        sources["vision"],
    )
    archive_log(prefix.with_suffix(".log"), prefix.with_suffix(".log.gz"))
    native = prefix.with_suffix(".npz")
    np.savez_compressed(native, **cross_runtime.native_arrays(prefix))
    report = compare(work, exp, record=True)
    print(json.dumps(report["candidate"], indent=2))


def compare(work, exp, record=False):
    _, candidate = fingerprint(exp)
    report = cross_runtime.evaluate(
        RESULTS / "fingerprint/hf-base.npz",
        EVIDENCE / "native-full-f16.npz",
        candidate,
        work / "native-trained-f16.npz",
    )
    if record:
        save(work / "cross-runtime-trained.json", report)
    if report["candidate_limits"] != read(EVIDENCE / "cross-runtime-control.json")["candidate_limits"]:
        raise ValueError("Control limits differ from the registered limits")
    if not (report["within_control_limits"] and report["top1_agrees"]):
        raise ValueError("Candidate failed cross-runtime checks")
    return report


def quantize(work, sources, precision, exp):
    outputs = []
    for component, source in sources.items():
        if component == "vision" and precision != "Q8_0":
            continue
        dest = exp.model(component, precision)
        with TemporaryDirectory(dir=MODELS) as tmp:
            output = Path(tmp) / dest.name
            log = Path(tmp) / "quantize.log"
            with log.open("wb") as stream:
                subprocess.run(
                    [QUANTIZER, "--max-buffer-size", "32", source, output, precision, "8"],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            archive_log(log, work / f"{component}-{precision}.log.gz")
            if table(component, source, exp.full).keys() != table(component, output, exp.full).keys():
                raise ValueError(f"Tensor names differ after PTQ: {component}")
            if dest.exists() and file_hash(dest) != file_hash(output):
                raise FileExistsError(dest)
            if not dest.exists():
                output.replace(dest)
        outputs.append(dest)
    files = [*sources.values(), *outputs]
    records = inventory(files)
    for path in files:
        records[path.name]["sha256"] = file_hash(path)
    save(
        work / f"trained-{precision}.json",
        {"build": "b13083", "max_buffer_mib": 32, "threads": 8, "files": records},
    )
    print(json.dumps(records, indent=2))


def audit(work, exp):
    """Replay fingerprints and verify provenance using only the committed files."""
    report = compare(work, exp)
    stored = read(work / "cross-runtime-trained.json")
    for section in ("candidate", "full_model_control"):
        for key, vector in report[section]["vectors"].items():
            for metric, value in vector.items():
                np.testing.assert_allclose(
                    value, stored[section]["vectors"][key][metric], rtol=1e-12, atol=1e-12
                )
    if not (stored["top1_agrees"] and stored["within_control_limits"]):
        raise ValueError("Stored cross-runtime result differs")
    metrics = exp.metrics
    source = read(metrics / "export.json")
    selected = read(metrics / "selection.json")["winner"]
    key = f"{selected['name']}/adapter-epoch{selected['epoch']}/adapter_model.safetensors"
    adapter = read(exp.adapters)[key]
    lora = read(work / "lora.json")
    if lora["adapter_sha256"] != adapter["sha256"]:
        raise ValueError("Reconstructed matrices refer to a different adapter")
    tensors = read(work / "trained-tensors.json")
    dev = "ce-dev" if exp.full else "kd-dev"
    trained = ROOT / "hw2/precision/trained"
    manifest = trained / dev / "manifest.json"
    extra = trained / f"{dev}-q5" / "manifest.json"
    kinds = ["Q8_0", "Q4_K_M"]
    if exp == SCALE:
        manifest = ROOT / "hw3/scale12k/dev/summary.json"
        kinds = ["Q8_0"]
    elif (work / "trained-Q5_K_M.json").exists() or (work.resolve().parent == EVIDENCE and extra.exists()):
        kinds.append("Q5_K_M")
    records = {}
    for kind in kinds:
        inventory_record = read(work / f"trained-{kind}.json")
        if (inventory_record["build"], inventory_record["threads"], inventory_record["max_buffer_mib"]) != (
            "b13083", 8, 32
        ):
            raise ValueError(f"Unexpected PTQ settings: {kind}")
        components = ("decoder", "vision") if kind == "Q8_0" else ("decoder",)
        for component in components:
            log = gzip.decompress((work / f"{component}-{kind}.log.gz").read_bytes()).decode()
            source_name = exp.model(component, "f16").name
            target_name = exp.model(component, kind).name
            if not any(
                source_name in line and f"{target_name}' as {kind} using 8 threads" in line
                for line in log.splitlines() if "llama_quantize: quantizing" in line
            ):
                raise ValueError(f"Unexpected PTQ source or target: {target_name}")
        for name, item in inventory_record["files"].items():
            if records.setdefault(name, item) != item:
                raise ValueError(f"Conflicting PTQ inputs: {name}")
    if exp == SCALE and manifest.exists():
        for block in ("first", "second"):
            for precision, config in (("f16", "scale-f16-225-on"), ("Q8_0", "scale-q8-225-on")):
                measured = read(manifest.parent / block / config / "run.json")["models"]
                expected = {}
                for component in STEMS:
                    name = exp.model(component, precision).name
                    info = records[name]
                    expected[name] = dict(bytes=info["total_bytes"], sha256=info["sha256"])
                if measured != expected:
                    raise ValueError(f"Incorrect dev weights: {block}/{config}")
    elif manifest.exists():
        models = read(manifest)["models"]
        if "Q5_K_M" in kinds and extra.exists():
            for name, info in read(extra)["models"].items():
                if models.setdefault(name, info) != info:
                    raise ValueError(f"Different inputs on the Q5 run: {name}")
        for name, info in records.items():
            if models[name] != {"bytes": info["total_bytes"], "sha256": info["sha256"]}:
                raise ValueError(f"Export and dev files differ: {name}")
    sizes = {}
    for pair in ["f16", *kinds]:
        vision = "f16" if pair == "f16" else "Q8_0"
        sizes[pair] = 0
        for component, precision in (("decoder", pair), ("vision", vision)):
            name = exp.model(component, precision).name
            info, detail = records[name], tensors[component]
            if precision == "f16":
                if source[f"{component}-f16.gguf"] != {
                    "bytes": info["total_bytes"],
                    "sha256": info["sha256"],
                }:
                    raise ValueError(f"Cloud export differs: {name}")
                frozen = detail["frozen_identical"] + len(detail["frozen_exact_after_fp16_roundtrip"])
                expected = block_count(component, exp.full) * (2 if component == "decoder" else 3)
                if (
                    lora[component]["matrices"] != expected
                    or lora[component]["max_abs"] != 0
                    or expected != detail["changed_weights"]
                    or frozen + expected != detail["tensors"]
                ):
                    raise ValueError(f"LoRA check differs: {name}")
            if (
                sum(info["tensors"].values()) != detail["tensors"]
                or sum(info["tensor_bytes"].values()) + info["metadata_and_padding_bytes"]
                != info["total_bytes"]
            ):
                raise ValueError(f"Inventory differs: {name}")
            sizes[pair] += info["total_bytes"]
    logs = []
    labels = ["verify", "lora", *kinds]
    if (work / "recovery-guard.jsonl").exists():
        labels.append("recovery")
    for label in labels:
        rows = [json.loads(line) for line in (work / f"{label}-guard.jsonl").read_text().splitlines()]
        if len(rows) < 2 or rows[0]["headroom_est_bytes"] < 10 << 30:
            raise ValueError(f"Missing startup headroom: {label}")
        logs.extend(rows)
    if any(
        r["pressure_level"] != 1
        or r["swap_used_bytes"]
        or r["swapout_pages"]
        or r["headroom_est_bytes"] < 5 << 30
        for r in logs
    ):
        raise ValueError("Memory guard breach")
    native = gzip.decompress((work / "native-trained-f16.log.gz").read_bytes())
    if b"mtmd_backends: using MTL0 backend" not in native or b"offloaded 29/29 layers to GPU" not in native:
        raise ValueError("Cannot confirm that both components ran on Metal")
    return {
        "pair_bytes": sizes,
        "min_headroom_est_bytes": min(r["headroom_est_bytes"] for r in logs),
        "guard_samples": len(logs),
        "checked_dev_manifest": manifest.exists(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "verify", "Q8_0", "Q4_K_M", "Q5_K_M"])
    parser.add_argument("work", type=Path)
    parser.add_argument("--source", type=Path)
    add_experiment(parser)
    args = parser.parse_args()
    exp = args.experiment
    if exp == SCALE and args.action not in ("audit", "verify", "Q8_0"):
        parser.error("12k protocol only measures Q8_0 against F16")
    if args.action == "audit":
        print(json.dumps(audit(args.work, exp), indent=2))
        return
    MODELS.mkdir(exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    manifest = read(exp.metrics / "export.json")
    source = args.source or exp.source
    sources = {}
    for component in STEMS:
        path = source / f"{component}-f16.gguf"
        if {"sha256": file_hash(path), "bytes": path.stat().st_size} != manifest[path.name]:
            raise ValueError(f"Unexpected F16 export: {path}")
        dest = exp.model(component, "f16")
        if not dest.exists():
            dest.symlink_to(path.resolve())
        if not dest.samefile(path):
            raise FileExistsError(dest)
        sources[component] = dest
    if args.action == "verify":
        verify(args.work, sources, exp)
    else:
        compare(args.work, exp)
        if exp == SCALE:
            meta, _ = fingerprint(exp)
            lora = read(args.work / "lora.json")
            if lora["adapter_sha256"] != meta["adapter_sha256"] or any(
                lora[k]["matrices"] != n or lora[k]["max_abs"] != 0
                for k, n in (("decoder", 56), ("vision", 96))
            ):
                raise ValueError("LoRA verification required before PTQ")
        quantize(args.work, sources, args.action, exp)


if __name__ == "__main__":
    main()
