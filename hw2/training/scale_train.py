"""One synchronized, full-depth CE-LoRA pass, frozen dev selection and cold export."""

from datetime import timedelta
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

import peft
from peft import PeftModel
import torch
import torch.distributed as dist
from torch.nn import functional as F
import transformers

from experiment import DATA, OUT, REV, batch, load, rows, save, seed, targets
from export_model import export_gguf
from fingerprint_export import save_fingerprint
from replay import normalize, markdown, distance
from scale_policy import (
    BATCH,
    BRANCH,
    CHECKS,
    MICRO,
    WARM,
    WEIGHTS,
    plan,
    rate,
    select,
    sha,
    summarize,
)

DEST = OUT / BRANCH
RANK = int(os.environ["LOCAL_RANK"])
WORLD = int(os.environ["WORLD_SIZE"])


def log(*args):
    if not RANK:
        print(*args, flush=True)


@torch.inference_mode(False)
def gather(value):
    result = [None] * WORLD
    dist.all_gather_object(result, value)
    return result


def collate(proc, samples, training):
    items = [batch(proc, row, training) for row in samples]
    width = max(item["input_ids"].shape[-1] for item in items)
    result = {}
    for key in items[0]:
        values = [item[key] for item in items]
        if key in ("input_ids", "attention_mask", "labels"):
            pad = dict(
                input_ids=proc.tokenizer.pad_token_id, attention_mask=0, labels=-100
            )[key]
            if not training and any(v.shape[-1] != width for v in values):
                raise ValueError("Unequal generation prompts")
            values = [F.pad(v, (0, width - v.shape[-1]), value=pad) for v in values]
        result[key] = torch.cat(values)
    return result


def answer_loss(model, inputs):
    # Same shift and masking as HF CausalLM, avoid projecting ~300 ignored prompt states.
    base = model.get_base_model()
    labels = inputs.pop("labels")[:, 1:]
    hidden = base.model(**inputs, use_cache=False).last_hidden_state[:, :-1]
    keep = labels != -100
    logits = base.lm_head(hidden[keep])
    losses = F.cross_entropy(logits.float(), labels[keep], reduction="none")
    return torch.stack([part.mean() for part in losses.split(keep.sum(1).tolist())])


@torch.inference_mode()
def score(model, proc, samples, name):
    started = time.monotonic()
    model.eval()
    records = []
    subset = samples[RANK::WORLD]
    eos = model.generation_config.eos_token_id or proc.tokenizer.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    for first in range(0, len(subset), 8):
        chunk = subset[first : first + 8]
        b = collate(proc, chunk, False)
        output = model.generate(
            **b, max_new_tokens=128, do_sample=False, use_cache=True
        )
        for row, ids in zip(
            chunk, output[:, b["input_ids"].shape[-1] :].tolist(), strict=True
        ):
            end = next((i + 1 for i, t in enumerate(ids) if t in eos), None)
            raw = proc.decode(
                ids[:end], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            a, btext = normalize(row["reference"]), normalize(raw)
            formatted = markdown(btext)
            records.append(
                dict(
                    **row,
                    prediction=raw,
                    formatted_prediction=formatted,
                    completion_tokens=end or len(ids),
                    truncated=end is None,
                    chars=len(a),
                    edits=distance(a, formatted),
                    raw_edits=distance(a, btext),
                )
            )
        if first % 80 == 0:
            log(
                name,
                len(records),
                "/",
                len(subset),
                "per GPU",
                round(time.monotonic() - started, 1),
            )
    combined = {r["id"]: r for shard in gather(records) for r in shard}
    if len(combined) != len(samples):
        raise ValueError("Duplicate or missing prediction")
    ordered = [combined[r["id"]] for r in samples]
    summary = summarize(ordered)
    if not RANK:
        (DEST / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered)
        )
        save(DEST / f"{name}.json", summary)
        log("SCORED", name, summary, round(time.monotonic() - started, 1))
    return summary


def digest(train):
    h = hashlib.sha256()
    for p in train:
        h.update(p.detach().cpu().numpy().tobytes())
    values = gather(h.hexdigest())
    if len(set(values)) != 1:
        raise RuntimeError(("replica mismatch", values))
    return values


def update(model, proc, group, step, params, opt, scaler):
    start = time.monotonic()
    model.train()
    opt.param_groups[0]["lr"] = rate(step)
    scale = scaler.get_scale()
    subset = group[RANK::WORLD]
    total = sum(WEIGHTS[r["group"]] for r in group)
    for attempt in range(5):
        opt.zero_grad(set_to_none=True)
        part = 0.0
        for first in range(0, len(subset), MICRO):
            chunk = subset[first : first + MICRO]
            b = collate(proc, chunk, True)
            with torch.autocast("cuda", dtype=torch.float16):
                ce = answer_loss(model, b)
                weights = ce.new_tensor([WEIGHTS[r["group"]] for r in chunk])
                loss = ce.dot(weights) / total
            scaler.scale(loss).backward()
            part += loss.item()
        # Each replica divides by the SAME global denominator above. Reduce by SUM.
        # Only 9.6 MB per step cross the CPU loopback. No T4 P2P/NCCL dependency.
        flat = torch.cat([p.grad.flatten() for p in params]).cpu()
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        values = flat.cuda().split([p.numel() for p in params])
        for p, v in zip(params, values, strict=True):
            p.grad.copy_(v.view_as(p))
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(norm):
            scaler.update()
            continue
        sums = (
            torch.stack(
                [
                    p.grad.norm()
                    for n, p in model.named_parameters()
                    if p.requires_grad and ".visual." in n
                ]
            )
            .sum()
            .item()
        )
        if not sums > 0 or not math.isfinite(part):
            raise ValueError((sums, part))
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        parts = gather(part)
        return dict(
            step=step,
            n=len(group),
            seconds=time.monotonic() - start,
            lr=rate(step),
            weighted_ce=sum(parts),
            norm=norm.item(),
            clipped_vision_grad_norm_sum=sums,
            scale_start=scale,
            scale_end=scaler.get_scale(),
            retries=attempt,
            ids=[r["id"] for r in group],
        )
    raise ValueError("Nonfinite gradients after 5 attempts")


def train():
    seed()
    DEST.mkdir(exist_ok=True)
    resume = OUT / "resume.pt"
    state = (
        torch.load(resume, map_location="cpu", weights_only=True)
        if resume.is_file()
        else None
    )
    start = state["step"] if state else 0
    warm = Path(os.environ["OCR_WARM"])
    adapter = DEST / f"adapter-epoch{CHECKS.index(start)}" if start else warm
    if RANK:
        dist.barrier()
    base, proc = load()
    if not RANK:
        dist.barrier()
    names = targets(base)
    model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
    modules = [name for name, layer in base.named_modules() if hasattr(layer, "lora_A")]
    params = [p for p in model.parameters() if p.requires_grad]
    if (
        len(names) != 88
        or set(names) != set(modules)
        or len(params) != 176
        or sum(p.numel() for p in params) != 2400256
        or any(p.dtype != torch.float32 for p in params)
    ):
        raise ValueError(("Unexpected trainable tensors", modules))
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    opt = torch.optim.AdamW(params, lr=rate(1), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    groups = plan(rows("train"))
    dev = rows("dev") + rows("dev-extra")
    initial = digest(params)
    if state:
        if initial != state["digests"]:
            raise ValueError("Resume state mismatch")
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        traces = json.loads((DEST / "steps.json").read_text())[:start]
        controls = {
            s: json.loads((DEST / f"dev-{s}.json").read_text())
            for s in CHECKS
            if s <= start
        }
    else:
        traces, controls = [], {}
        sample = collate(proc, rows("calib")[:1], True)
        model.eval()
        with torch.inference_mode():
            ref = model(**sample, use_cache=False).loss.item()
            compact = answer_loss(model, sample).item()
        if abs(ref - compact) > 0.01 or not math.isfinite(ref + compact):
            raise ValueError(("Causal CE mismatch", ref, compact))
        if not RANK:
            save(
                DEST / "config.json",
                dict(
                    base_revision=REV,
                    initial_adapter=WARM,
                    targets=names,
                    seed=42,
                    shuffle_seed=43,
                    trainable=sum(p.numel() for p in params),
                    mask=[],
                    rank=8,
                    alpha=16,
                    torch=str(torch.__version__),
                    transformers=transformers.__version__,
                    peft=peft.__version__,
                    device=torch.cuda.get_device_name(),
                    world_size=WORLD,
                    global_batch=BATCH,
                    micro_batch=MICRO,
                    weights=WEIGHTS,
                    checks=CHECKS,
                    initial_digests=initial,
                    calib_ce_hf=ref,
                    calib_ce_answer_only=compact,
                ),
            )
        log("PARAMETERS VERIFIED", initial, "CE", ref, compact)
        controls[0] = score(model, proc, dev, "dev-0")
    opt.zero_grad(set_to_none=True)
    for step in range(start + 1, len(groups) + 1):
        record = update(model, proc, groups[step - 1], step, params, opt, scaler)
        traces.append(record)
        if step <= 3 or step % 10 == 0:
            log(
                "STEP",
                step,
                "weighted CE",
                round(record["weighted_ce"], 4),
                "sec",
                round(record["seconds"], 3),
                "max GB",
                round(torch.cuda.max_memory_allocated() / 1e9, 2),
            )
        if step in CHECKS:
            hashes = digest(params)
            if not RANK:
                model.save_pretrained(DEST / f"adapter-epoch{CHECKS.index(step)}")
                save(DEST / "steps.json", traces)
                save(DEST / f"replicas-{step}.json", hashes)
            controls[step] = score(model, proc, dev, f"dev-{step}")
            if not RANK:
                tmp = resume.with_suffix(".tmp")
                torch.save(
                    dict(
                        step=step,
                        optimizer=opt.state_dict(),
                        scaler=scaler.state_dict(),
                        digests=hashes,
                    ),
                    tmp,
                )
                tmp.replace(resume)
            dist.barrier()
    selection = select(controls)
    devices = gather(
        dict(
            rank=RANK,
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
        )
    )
    if not RANK:
        save(OUT / "selection.json", selection)
        save(
            DEST / "runtime.json",
            dict(
                steps=len(traces),
                total_step_seconds=sum(r["seconds"] for r in traces),
                median_step_seconds=statistics.median(r["seconds"] for r in traces),
                devices=devices,
            ),
        )
    log("FROZEN SELECTION", selection)
    return selection["winner"]


def export(winner):
    seed()
    base, proc = load()
    adapter = DEST / f"adapter-epoch{winner['epoch']}"
    model = PeftModel.from_pretrained(base, adapter).eval()
    if not RANK:
        merged = save_fingerprint(
            model,
            proc,
            DATA,
            "scale12k",
            winner,
            sha(adapter / "adapter_model.safetensors"),
        )
    else:
        merged = model.merge_and_unload(safe_merge=True).eval()
    dist.barrier()
    for split in ("test", "test-extra"):
        score(merged, proc, rows(split), "selected-" + split)
    dist.destroy_process_group()
    if not RANK:
        export_gguf(merged, proc)
        path = OUT.parent / "export"
        for component, size in (("decoder", 6 << 20), ("vision", 128 << 10)):
            with (path / f"{component}-f16.gguf").open("rb") as f:
                (path / f"{component}.head").write_bytes(f.read(size))
        log("EXPORTED", (OUT / "export.json").read_text())


if __name__ == "__main__":
    torch.cuda.set_device(RANK)
    dist.init_process_group("gloo", timeout=timedelta(minutes=20))
    winner = train()
    gc.collect()
    torch.cuda.empty_cache()
    export(winner)
