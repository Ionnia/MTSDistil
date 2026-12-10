"""Resolve decoder and vision GGUF metadata from the original HW2 exports."""
import json
from pathlib import Path

HW2 = Path(__file__).resolve().parents[2] / "hw2"
SOURCE = HW2 / "precision/trained/test/manifest.json"
EXPORT = HW2 / "pruning/evidence/trained-scale12k/trained-Q8_0.json"
SCALE = "scale-q8"


def weights_for(profile, test):
    if profile == SCALE:
        files = json.loads(EXPORT.read_text())["files"]
        models = {k: {"bytes": v["total_bytes"], "sha256": v["sha256"]} for k, v in files.items()}
        parts = ("Q8_0-trained-scale12k",) * 2
    else:
        models = test["models"]
        parts = test["pairs"][profile]
    names = [f"{prefix}Qwen2-VL-2B-Instruct-{part}.gguf"
             for prefix, part in zip(("", "mmproj-"), parts, strict=True)]
    return {name: models[name] for name in names}
