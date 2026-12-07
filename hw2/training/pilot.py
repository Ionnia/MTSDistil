"""Measure the actual Kaggle device and one LoRA training microstep on a public smoke input."""

import importlib.metadata as md
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from PIL import Image, ImageDraw

OUT = Path("/kaggle/working")
MODEL = "Qwen/Qwen2-VL-2B-Instruct"
REV = "1860c46f12b7449d0f5b426a7474ab715342bc65"


def main():
    import torch

    data = {
        "time": time.time(),
        "device": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version",
                "--format=csv",
            ],
            text=True,
        ),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    print(data, flush=True)
    dest = OUT / "pilot.json"
    dest.write_text(json.dumps(data, indent=2))
    try:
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
        from peft import LoraConfig, get_peft_model
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        proc = AutoProcessor.from_pretrained(
            MODEL, revision=REV, min_pixels=176400, max_pixels=176400
        )
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL, revision=REV, dtype=torch.float16, attn_implementation="sdpa"
        ).cuda()
        modules = [
            n
            for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear)
            and (
                n.endswith((".self_attn.q_proj", ".self_attn.v_proj"))
                or ".visual.blocks." in n
                and n.endswith(".attn.qkv")
            )
        ]
        model = get_peft_model(
            model, LoraConfig(r=8, lora_alpha=16, target_modules=modules)
        )
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.train()
        img = Image.new("RGB", (1260, 140), "white")
        ImageDraw.Draw(img).text((30, 50), "x + 2", fill="black")
        msgs = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": "Transcribe."}],
            }
        ]
        prompt = proc.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        batch = proc(
            text=[prompt + "$x+2$<|im_end|>"], images=[img], return_tensors="pt"
        ).to("cuda")
        prefix = proc(text=[prompt], images=[img], return_tensors="pt").input_ids.size(
            1
        )
        labels = batch.input_ids.clone()
        labels[:, :prefix] = -100
        elapsed = []
        for _ in range(4):
            torch.cuda.synchronize()
            t = time.perf_counter()
            loss = model(**batch, labels=labels, use_cache=False).loss
            loss.backward()
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            elapsed.append(time.perf_counter() - t)
        data.update(
            modules=len(modules),
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            seconds=elapsed,
            loss=float(loss.detach()),
            transformers=md.version("transformers"),
            peft=md.version("peft"),
        )
    except Exception:
        data["error"] = traceback.format_exc()
    dest.write_text(json.dumps(data, indent=2))
    print(data, flush=True)
    if "error" in data:
        raise RuntimeError(data["error"])


if __name__ == "__main__":
    main()
