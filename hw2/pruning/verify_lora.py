"""Reconstruct every trained GGUF matrix from the saved FP32 PEFT factors."""

import argparse
import json
from pathlib import Path

import numpy as np

from export_hf import tensor_header
from trained_export import DECODER, FLOAT, ROOT, SCALE, VISION, add_experiment, block_count, file_hash, read, table

METRICS = ROOT / ".local/kaggle-ocr-learning-v1/measurements/metrics"


def adapter_path(root, exp):
    expected = read(exp.adapters)
    selected = read(exp.metrics / "selection.json")["winner"]
    key = f"{selected['name']}/adapter-epoch{selected['epoch']}"
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        file = root / key / name
        if file_hash(file) != expected[f"{key}/{name}"]["sha256"]:
            raise ValueError(f"Incorrect adapter: {file}")
    config = read(root / key / "adapter_config.json")
    if (config["r"], config["lora_alpha"], config["use_rslora"], config["use_dora"]) != (8, 16, False, False):
        raise ValueError("Expected ordinary rank-8 LoRA with scale 2")
    return root / key / "adapter_model.safetensors"


def factors(header, start, path, layer):
    for letter in "AB":
        entry = header.pop(f"base_model.model.model.{layer}.lora_{letter}.weight")
        size = int(np.prod(entry["shape"]))
        if entry["dtype"] != "F32":
            raise ValueError("Expected FP32 adapter")
        yield np.fromfile(path, "<f4", count=size, offset=start + entry["data_offsets"][0]).reshape(
            entry["shape"]
        )


def check_values(name, weight, a, b, merged):
    # In this PEFT merge the update is rounded to FP16 *before* the residual
    # addition. Keeping it in FP32 until the final cast gives different weights.
    update = (2 * np.einsum("ik,kj->ij", b, a)).astype("<f2")
    delta = float(np.max(np.abs((weight + update).astype("<f4") - merged)))
    if delta != 0:
        raise ValueError(f"Reconstructed LoRA weight differs from GGUF: {name}, max abs {delta}")
    return delta


def verify(metrics, exp):
    full = exp.full
    path = adapter_path(metrics, exp)
    with path.open("rb") as stream:
        header, start = tensor_header(stream)
    report = {"adapter_sha256": file_hash(path), "rank": 8, "scale": 2}
    for component in ("decoder", "vision"):
        vision = component == "vision"
        projector = VISION if full else FLOAT / "vision-cal-v28.gguf"
        original = projector if vision else DECODER
        trained = exp.model(component, "f16")
        src, dst = table(component, original, full), table(component, trained, full)
        matrices = count = 0
        maximum = 0.0
        for i in range(block_count(component, full)):
            if vision:
                a, b = factors(header, start, path, f"visual.blocks.{i}.attn.qkv")
            for j, p in enumerate("qkv" if vision else "qv"):
                name = f"{'v.' if vision else ''}blk.{i}.attn_{p}.weight"
                if vision:
                    right = np.split(b, 3)[j]
                else:
                    a, right = factors(header, start, path, f"language_model.layers.{i}.self_attn.{p}_proj")
                shape = (right.shape[0], a.shape[1])
                n = shape[0] * shape[1]
                if not src[name][1:] == dst[name][1:] == (n * 2, 1):
                    raise ValueError(f"Incorrect FP16 payload size or type: {name}")
                before = np.fromfile(original, "<f2", count=n, offset=src[name][0]).reshape(shape)
                after = np.fromfile(trained, "<f2", count=n, offset=dst[name][0]).reshape(shape)
                maximum = max(maximum, check_values(name, before, a, right, after))
                matrices += 1
                count += n
        report[component] = {"matrices": matrices, "identical_values": count, "max_abs": maximum}
    if header:
        raise ValueError("Unconsumed adapter factors")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_experiment(cli)
    cli.add_argument("--metrics", type=Path)
    args = cli.parse_args()
    root = args.metrics or (SCALE.source.parent if args.experiment == SCALE else METRICS)
    print(json.dumps(verify(root, args.experiment), indent=2))
