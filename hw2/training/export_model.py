"""Select checkpoints on dev, re-load the selected adapter, merge it and export both F16 GGUFs."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import shutil

from peft import PeftModel
import requests
import torch
from torch.nn import functional as F
from experiment import OUT, load, batch, rows, seed, save, evaluate
from hf_layers import apply_pruning, fingerprint


def select():
    candidates = []
    for name in ("full-ce", "pruned-ce", "pruned-kd"):
        dest = OUT / name
        base = json.loads((dest / "dev-epoch0.json").read_text())
        for scorefile in sorted(dest.glob("dev-epoch[1-9].json")):
            score = json.loads(scorefile.read_text())
            epoch = int(scorefile.stem.split("epoch")[1])
            passed = score["formula"]["exact"] > base["formula"]["exact"] and all(
                score[g]["cer"] <= base[g]["cer"] + 0.01 for g in ("text", "mixed")
            )
            candidates.append(
                {
                    "name": name,
                    "epoch": epoch,
                    "passed": passed,
                    "formula_exact": score["formula"]["exact"],
                    "text_cer": score["text"]["cer"],
                    "mixed_cer": score["mixed"]["cer"],
                }
            )
    compact = [c for c in candidates if c["name"] != "full-ce"]
    # If no compact model passes, retain the best compact result as an experimental artifact.
    winner = max(
        compact,
        key=lambda c: (
            c["passed"],
            c["formula_exact"],
            -c["mixed_cer"],
            -c["text_cer"],
            c["name"] == "pruned-ce",
            -c["epoch"],
        ),
    )
    save(
        OUT / "selection.json",
        {"winner": winner, "candidates": candidates, "production_accepted": False},
    )
    return winner


def main():
    winner = select()
    seed()
    model, processor = load()
    baseline = evaluate(model, processor, "test", OUT / "full-base-public-test.jsonl")
    save(OUT / "full-base-public-test.json", baseline)
    masks = json.loads((OUT / "mask.json").read_text())
    apply_pruning(model, {"vision": masks["vision"]})
    model = PeftModel.from_pretrained(
        model, OUT / winner["name"] / ("adapter-epoch" + str(winner["epoch"]))
    )
    model.eval()
    calibration = batch(processor, rows("calib")[0], False)
    before = fingerprint(model.get_base_model(), calibration)
    model = model.merge_and_unload(safe_merge=True).eval()
    after = fingerprint(model, calibration, before["token"])
    compare = {
        k: {
            "max_abs": (before[k] - after[k]).abs().max().item(),
            "cosine": F.cosine_similarity(
                before[k].flatten(), after[k].flatten(), dim=0
            ).item(),
            "argmax_same": before[k].argmax(-1).equal(after[k].argmax(-1)),
        }
        for k in ("vision", "prefill", "cached_step")
    }
    save(OUT / "selected-fp16-merge.json", compare)
    score = evaluate(model, processor, "test", OUT / "selected-public-test.jsonl")
    save(OUT / "selected-public-test.json", score)
    export_gguf(model, processor)


def export_gguf(model, processor):
    weights = Path("/kaggle/temp/merged")
    weights.mkdir(exist_ok=True, parents=True)
    model.save_pretrained(weights, safe_serialization=True)
    processor.save_pretrained(weights)
    del model
    torch.cuda.empty_cache()
    tag = "b13083"
    repo = Path("/kaggle/temp/llama.cpp-" + tag)
    if not repo.exists():
        archive = repo.with_suffix(".tgz")
        with requests.get(
            "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/" + tag,
            stream=True,
            timeout=120,
        ) as stream:
            stream.raise_for_status()
            with archive.open("wb") as dest:
                shutil.copyfileobj(stream.raw, dest)
        with tarfile.open(archive) as t:
            t.extractall(repo.parent, filter="data")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            str(repo / "gguf-py"),
            "sentencepiece",
            "protobuf",
        ],
        check=True,
    )
    out = Path("/kaggle/working/export")
    out.mkdir(exist_ok=True)
    for name, extra in [("decoder-f16.gguf", []), ("vision-f16.gguf", ["--mmproj"])]:
        subprocess.run(
            [
                sys.executable,
                str(repo / "convert_hf_to_gguf.py"),
                str(weights),
                "--outtype",
                "f16",
                "--outfile",
                str(out / name),
                *extra,
            ],
            check=True,
        )
    import hashlib

    manifest = {}
    for f in sorted(out.glob("*.gguf")):
        with f.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest[f.name] = {"bytes": f.stat().st_size, "sha256": digest}
    if len(manifest) != 2:
        raise RuntimeError(manifest)
    save(OUT / "export.json", manifest)


if __name__ == "__main__":
    main()
