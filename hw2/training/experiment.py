"""Kaggle branches for calibrated dense pruning and supervised/feature-distilled LoRA."""

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time

from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from peft import LoraConfig, get_peft_model
from replay import markdown, normalize, distance
from hf_layers import calibrate, apply_pruning, verify_parity, fingerprint

MODEL = "Qwen/Qwen2-VL-2B-Instruct"
REV = "1860c46f12b7449d0f5b426a7474ab715342bc65"
PROMPT = (
    "Перепиши ровно одну строку с изображения. Сохрани язык, регистр, знаки "
    "и структуру Markdown. Математику запиши в LaTeX между одиночными "
    "знаками доллара. Выведи только расшифровку, без пояснений."
)
DOC = [
    {"role": "system", "content": PROMPT},
    {"role": "user", "content": [{"type": "image"}]},
]
DATA = Path(os.environ.get("OCR_DATA", "/kaggle/temp/public"))
OUT = Path(os.environ.get("OCR_OUT", "/kaggle/working/metrics"))
CACHE = Path(os.environ.get("OCR_CACHE", "/kaggle/temp/teacher"))
BATCH = 16


def save(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2))
    tmp.replace(p)


def rows(split):
    return [json.loads(l) for l in (DATA / (split + ".jsonl")).read_text().splitlines()]


def seed():
    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


def load():
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL, revision=REV, dtype=torch.float16, attn_implementation="sdpa"
    ).cuda()
    proc = AutoProcessor.from_pretrained(
        MODEL, revision=REV, min_pixels=176400, max_pixels=176400, use_fast=False
    )
    return model, proc


def image(row):
    path = DATA / row["image"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(row["id"])
    with Image.open(path) as im:
        return ImageOps.pad(
            im.convert("RGB"),
            (1260, 140),
            method=Image.Resampling.LANCZOS,
            color="white",
        )


def batch(proc, row, training):
    img = image(row)
    prompt = proc.apply_chat_template(DOC, tokenize=False, add_generation_prompt=True)
    encoded = proc(text=[prompt], images=[img], return_tensors="pt")
    if int(encoded["image_grid_thw"].prod()) != 900:
        raise ValueError(encoded["image_grid_thw"])
    if training:
        target = proc.tokenizer(
            row["reference"] + "<|im_end|>",
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"]
        prefix = encoded.input_ids
        ids = torch.cat((prefix, target), 1)
        encoded["input_ids"] = ids
        encoded["attention_mask"] = torch.ones_like(ids)
        labels = ids.clone()
        labels[:, : prefix.size(1)] = -100
        encoded["labels"] = labels
    return {
        k: v.to("cuda", dtype=torch.float16 if k == "pixel_values" else v.dtype)
        for k, v in encoded.items()
    }


def prepare():
    seed()
    model, proc = load()
    c = [(r["group"], batch(proc, r, True)) for r in rows("calib")]
    native = Path("calibrated-vision.json")
    masks = {}
    if native.exists():
        ranked = json.loads(native.read_text())
        calib_digest = hashlib.sha256((DATA / "calib.jsonl").read_bytes()).hexdigest()
        if len(ranked["removed"]) != 4 or ranked["calib_manifest_sha256"] != calib_digest:
            raise ValueError("Native shortlist must match this calibration data and target depth")
        masks["vision"] = ranked["removed"]
        save(OUT / "vision-ranking-native.json", ranked)
        stages = []
    else:
        stages = [("vision", 4), ("decoder", 2)]
    for component, n in stages:
        t = time.perf_counter()
        ranking = calibrate(model, c, component, n, shortlist=2)
        save(OUT / (component + "-ranking.json"), ranking)
        masks[component] = ranking["removed"]
        print(
            "CALIBRATED",
            component,
            masks[component],
            round(time.perf_counter() - t, 1),
            flush=True,
        )
    save(OUT / "mask.json", masks)
    CACHE.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    with torch.inference_mode():
        for row in rows("train"):
            b = batch(proc, row, False)
            h = model.model.visual(b["pixel_values"], grid_thw=b["image_grid_thw"])
            if list(h.shape) != [225, 1536]:
                raise ValueError(h.shape)
            torch.save(h.detach().cpu().half(), CACHE / (row["id"] + ".pt"))
    save(
        OUT / "teacher.json",
        {
            "n": len(rows("train")),
            "shape": [225, 1536],
            "storage": "float16",
            "seconds": time.perf_counter() - t,
        },
    )
    for component in masks:
        if component == "decoder":
            del model
            gc.collect()
            torch.cuda.empty_cache()
            model, _ = load()
        result = verify_parity(model, c[0][1], {component: masks[component]})
        save(OUT / (component + "-parity.json"), result)
        print("PARITY", component, result, flush=True)
        if not result["passed"] or not result["next_token_equal"]:
            raise RuntimeError(result)


@torch.inference_mode()
def evaluate(model, proc, split, out):
    model.eval()
    summ = defaultdict(lambda: {"n": 0, "edits": 0, "chars": 0, "exact": 0})
    with out.open("w") as f:
        for row in rows(split):
            b = batch(proc, row, False)
            pred = model.generate(
                **b, max_new_tokens=128, do_sample=False, use_cache=True
            )
            tokens = pred[0, b["input_ids"].size(1) :]
            raw = proc.decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            a, btext = normalize(row["reference"]), normalize(raw)
            formatted = markdown(btext)
            s = summ[row["group"]]
            raw_edits = distance(a, btext)
            edits = distance(a, formatted)
            s["n"] += 1
            s["edits"] += edits
            s["chars"] += len(a)
            s["exact"] += edits == 0
            s["raw_edits"] = s.get("raw_edits", 0) + raw_edits
            s["raw_exact"] = s.get("raw_exact", 0) + (raw_edits == 0)
            record = {
                **row,
                "prediction": raw,
                "formatted_prediction": formatted,
                "completion_tokens": tokens.numel(),
                "truncated": tokens.numel() == 128,
                "edits": edits,
                "raw_edits": raw_edits,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    for s in summ.values():
        s["cer"] = s["edits"] / max(1, s["chars"])
    return dict(summ)


def targets(model):
    names = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
        and (
            name.endswith((".self_attn.q_proj", ".self_attn.v_proj"))
            or (".visual.blocks." in name and name.endswith(".attn.qkv"))
        )
    ]
    if not any(".visual." in n for n in names):
        raise ValueError(names)
    return names


def run_branch(name, epochs):
    seed()
    model, proc = load()
    masks = json.loads((OUT / "mask.json").read_text())
    shortened = name.startswith("pruned")
    if shortened:
        apply_pruning(model, {"vision": masks["vision"]})
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    base = evaluate(model, proc, "dev", dest / "dev-epoch0.jsonl")
    save(dest / "dev-epoch0.json", base)
    if name == "pruned-bare":
        return
    visual = model.model.visual
    modules = targets(model)
    model = get_peft_model(
        model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=modules)
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    train = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(train, lr=1e-4, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    lengths = []
    steps = 0
    best_count = base["formula"]["exact"]
    stalled = 0
    traces = []
    save(
        dest / "config.json",
        {
            "base_revision": REV,
            "seed": 42,
            "effective_batch": BATCH,
            "rank": 8,
            "alpha": 16,
            "lr": 1e-4,
            "epochs": epochs,
            "targets": modules,
            "trainable": sum(p.numel() for p in train),
            "mask": masks["vision"] if shortened else [],
            "teacher_coefficient": 0.1 if name.endswith("kd") else 0.0,
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(),
            "grad_checkpointing": "nonreentrant",
            "weight_decay": 0.0,
        },
    )
    for epoch in range(1, epochs + 1):
        model.train()
        dataset = rows("train")
        random.Random(42 + epoch).shuffle(dataset)
        for first in range(0, len(dataset), BATCH):
            group = dataset[first : first + BATCH]
            opt.zero_grad(set_to_none=True)
            start = time.perf_counter()
            total_ce = 0.0
            total_kd = 0.0
            for row in group:
                b = batch(proc, row, True)
                seen = []

                def hook(_module, _args, outputs):
                    seen.append(outputs)

                handle = (
                    visual.merger.register_forward_hook(hook)
                    if name.endswith("kd")
                    else None
                )
                try:
                    with torch.autocast("cuda", dtype=torch.float16):
                        ce = model(**b, use_cache=False).loss
                        kd = ce.new_zeros(())
                        if handle:
                            teacher = torch.load(
                                CACHE / (row["id"] + ".pt"),
                                map_location="cuda",
                                weights_only=True,
                            )
                            kd = (
                                (
                                    F.normalize(seen[0].float(), dim=-1)
                                    - F.normalize(teacher.float(), dim=-1)
                                )
                                .square()
                                .sum(-1)
                                .mean()
                            )
                        loss = (ce + 0.1 * kd) / len(group)
                    scaler.scale(loss).backward()
                    total_ce += ce.detach().item()
                    total_kd += kd.detach().item()
                finally:
                    if handle:
                        handle.remove()
            scaler.unscale_(opt)
            vision_grad = sum(
                p.grad.detach().float().norm().item()
                for n, p in model.named_parameters()
                if ".visual." in n and p.grad is not None
            )
            grad_norm = torch.nn.utils.clip_grad_norm_(train, 1.0)
            if not (
                vision_grad > 0
                and math.isfinite(vision_grad)
                and torch.isfinite(grad_norm)
            ):
                raise ValueError(("grad", vision_grad, grad_norm))
            scaler.step(opt)
            scaler.update()
            steps += 1
            torch.cuda.synchronize()
            dt = time.perf_counter() - start
            lengths.append(dt)
            step = {
                "epoch": epoch,
                "step": steps,
                "n": len(group),
                "seconds": dt,
                "ce": total_ce / len(group),
                "kd": total_kd / len(group),
                "vision_grad_norm_sum": vision_grad,
            }
            traces.append(step)
            print(name, steps, round(dt, 2), round(step["ce"], 3), flush=True)
        save(dest / "steps.json", traces)
        model.save_pretrained(dest / f"adapter-epoch{epoch}")
        score = evaluate(model, proc, "dev", dest / f"dev-epoch{epoch}.jsonl")
        save(dest / f"dev-epoch{epoch}.json", score)
        improved = score["formula"]["exact"] > best_count and all(
            score[g]["cer"] <= base[g]["cer"] + 0.01 for g in ("text", "mixed")
        )
        if improved:
            best_count = score["formula"]["exact"]
            stalled = 0
        else:
            stalled += 1
        if stalled >= 2:
            break
    save(
        dest / "runtime.json",
        {
            "steps": steps,
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "peak_reserved": torch.cuda.max_memory_reserved(),
            "median_optimizer_seconds": statistics.median(lengths),
        },
    )
    model.eval()
    sample = batch(proc, rows("calib")[0], False)
    before = fingerprint(model.get_base_model(), sample)
    merged = model.merge_and_unload(safe_merge=True)
    after = fingerprint(merged, sample, before["token"])
    parity = {
        k: {
            "max_abs": (before[k] - after[k]).abs().max().item(),
            "cosine": F.cosine_similarity(
                before[k].flatten(), after[k].flatten(), dim=0
            ).item(),
        }
        for k in ["vision", "prefill", "cached_step"]
    }
    parity["argmax_same"] = (
        before["prefill"].argmax(-1).equal(after["prefill"].argmax(-1))
    )
    save(dest / "last-merge-parity.json", parity)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "branch",
        choices=["prepare", "full-ce", "pruned-bare", "pruned-ce", "pruned-kd"],
    )
    p.add_argument("--epochs", type=int, default=3)
    a = p.parse_args()
    if a.branch == "prepare":
        prepare()
    else:
        run_branch(a.branch, a.epochs)
