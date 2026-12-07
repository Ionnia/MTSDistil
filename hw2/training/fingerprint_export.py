"""Export matched HF FP16 tensors for checking the native GGUF execution graph."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageOps

MODEL = "Qwen/Qwen2-VL-2B-Instruct"
REV = "1860c46f12b7449d0f5b426a7474ab715342bc65"
RAW = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Transcribe.<|im_end|>\n<|im_start|>assistant\n"
CAL = "mw-004970a2ad0fcb27.png"


def run(mode):
    os.environ.update(USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "transformers==4.57.3",
            "peft==0.17.1",
        ],
        check=True,
    )
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    from hf_layers import apply_pruning

    proc = AutoProcessor.from_pretrained(
        MODEL, revision=REV, use_fast=False, min_pixels=176400, max_pixels=176400
    )
    model = (
        Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL, revision=REV, dtype=torch.float16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    sel = None
    if mode in ("trained", "full"):
        choices = list(root.rglob("selection.json"))
        if len(choices) != 1:
            raise ValueError(choices)
        metrics = choices[0].parent
        selection = json.loads(choices[0].read_text())
        if mode == "trained":
            sel = selection["winner"]
            mask = json.loads((metrics / "mask.json").read_text())
            apply_pruning(model, {"vision": mask["vision"]})
        else:
            # Pre-specified full-depth control at the same update count as the winner.
            sel = next(
                c
                for c in selection["candidates"]
                if c["name"] == "full-ce" and c["epoch"] == 3
            )
            if selection["winner"]["epoch"] != sel["epoch"]:
                raise ValueError("Expected matched three-epoch checkpoints")
        adapter = metrics / sel["name"] / ("adapter-epoch" + str(sel["epoch"]))
        adapter_sha = hashlib.sha256(
            (adapter / "adapter_model.safetensors").read_bytes()
        ).hexdigest()
        model = PeftModel.from_pretrained(model, adapter).eval()
    model = save_fingerprint(
        model,
        proc,
        Path("/kaggle/input"),
        mode,
        sel,
        adapter_sha if sel is not None else None,
    )
    if mode == "full":
        from export_model import export_gguf

        export_gguf(model, proc)


def save_fingerprint(model, proc, root, mode, sel, adapter_sha):
    import torch
    from hf_layers import fingerprint

    paths = list(root.rglob(CAL))
    if not paths:
        raise FileNotFoundError(CAL)
    hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if len(hashes) != 1:
        raise ValueError(hashes)
    with Image.open(paths[0]) as im:
        padded = ImageOps.pad(
            im.convert("RGB"),
            (1260, 140),
            method=Image.Resampling.LANCZOS,
            color="white",
        )
    buf = io.BytesIO()
    padded.save(buf, format="PNG")
    png_hash = hashlib.sha256(buf.getvalue()).hexdigest()
    batch = proc(text=[RAW], images=[padded], return_tensors="pt")
    batch = {
        k: v.to("cuda", dtype=torch.float16 if k == "pixel_values" else v.dtype)
        for k, v in batch.items()
    }
    token = torch.tensor([[42]], dtype=torch.long)
    if sel is not None:
        before = fingerprint(model.get_base_model(), batch, token)
        model = model.merge_and_unload(safe_merge=True).eval()
    values = fingerprint(model, batch, token)
    dest = Path("/kaggle/working") / ("hf-" + mode + ".npz")
    np.savez_compressed(
        dest,
        vision=values["vision"].reshape(225, 1536).numpy(),
        prefill=values["prefill"].flatten().numpy(),
        cached_step=values["cached_step"].flatten().numpy(),
        input_ids=batch["input_ids"].cpu().numpy().flatten(),
        grid_thw=batch["image_grid_thw"].cpu().numpy().flatten(),
        forced_token=np.array([42]),
    )
    meta = {
        "mode": mode,
        "teacher_forced_token": 42,
        "raw_prompt": RAW,
        "source_png": CAL,
        "source_sha256": hashes.pop(),
        "padded_sha256": png_hash,
        "padded_pixels_sha256": hashlib.sha256(padded.tobytes()).hexdigest(),
        "shape": {k: list(v.shape) for k, v in np.load(dest).items()},
        "device": torch.cuda.get_device_name(),
        "revision": REV,
        "selected": sel,
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    }
    if sel is not None:
        meta["adapter_sha256"] = adapter_sha
        meta["fp16_merge"] = {
            key: {
                "max_abs": (before[key] - values[key]).abs().max().item(),
                "argmax_same": before[key].argmax(-1).equal(values[key].argmax(-1)),
            }
            for key in ("vision", "prefill", "cached_step")
        }
    dest.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["base", "trained", "full"])
    run(p.parse_args().mode)
