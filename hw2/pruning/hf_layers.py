"""Layer selection, physical removal and bypass parity for transformers==4.57.3 Qwen2-VL."""
from collections import defaultdict
from contextlib import contextmanager
from statistics import mean

import torch
import torch.nn.functional as F


def towers(model):
    return model.model.visual, model.model.language_model


def layer_list(model, component):
    visual, language = towers(model)
    if component == "vision":
        return visual.blocks
    if component == "decoder":
        return language.layers
    raise ValueError(f"Unsupported component {component}")


def keep_indices(blocks, removed):
    removed = list(removed)
    if len(set(removed)) != len(removed) or not set(removed) <= set(range(len(blocks))):
        raise ValueError(f"Invalid removed indices {removed} for {len(blocks)} blocks")
    keep = [i for i in range(len(blocks)) if i not in removed]
    if not keep:
        raise ValueError("At least one block must survive")
    return keep


def apply_pruning(model, mask):
    """Physically shrink the two ModuleLists, configs and cache numbering in-place."""
    vision, language = towers(model)
    kept_v = keep_indices(vision.blocks, mask.get("vision", []))
    kept_d = keep_indices(language.layers, mask.get("decoder", []))
    vision.blocks = torch.nn.ModuleList([vision.blocks[i] for i in kept_v])
    vision.config.depth = len(kept_v)
    model.config.vision_config.depth = len(kept_v)
    language.layers = torch.nn.ModuleList([language.layers[i] for i in kept_d])
    types = [layer.attention_type for layer in language.layers]
    for config in (language.config, model.config.text_config):
        config.num_hidden_layers = len(kept_d)
        config.layer_types = types
        config.max_window_layers = min(config.max_window_layers, len(kept_d))
    language.has_sliding_layers = "sliding_attention" in types
    for new, layer in enumerate(language.layers):
        layer.self_attn.layer_idx = new
    return {"vision": kept_v, "decoder": kept_d}


@contextmanager
def bypass(model, mask):
    """Keep original objects/config; skip entire residual blocks during the forward."""
    saved = []
    try:
        for component in ("vision", "decoder"):
            blocks = layer_list(model, component)
            skip = mask.get(component, [])
            keep_indices(blocks, skip)
            for i in skip:
                layer = blocks[i]
                saved.append((layer, layer.__dict__.get("forward")))
                if component == "vision":
                    layer.forward = lambda hidden_states, **kwargs: hidden_states
                else:
                    layer.forward = lambda hidden_states, **kwargs: (hidden_states,)
        yield
    finally:
        for layer, previous in saved:
            if previous is None:
                del layer.forward
            else:
                layer.forward = previous


@torch.inference_mode()
def calibrate(model, batches, component, count, shortlist=2):
    """Round-wise cosine ranking + token CE ablations, macro-averaged over groups.

    batches contains (group, kwargs). One unpadded image/row per batch; answer labels
    use -100 for prompt and padding. The caller places tensors on the model device.
    """
    model.eval()
    batches = list(batches)
    blocks = layer_list(model, component)
    if not batches or not 0 < count < len(blocks) or shortlist < 1:
        raise ValueError("Invalid calibration size")
    for group, inputs in batches:
        if inputs["input_ids"].shape[0] != 1 or not (inputs["labels"][:, 1:] != -100).any():
            raise ValueError(f"Expected one labelled answer in {group}")
    removed, rounds = [], []
    for _ in range(count):
        scores = {i: defaultdict(list) for i in range(len(blocks)) if i not in removed}
        base = defaultdict(list)
        for group, inputs in batches:
            valid = inputs["attention_mask"].bool()
            def capture(i):
                def hook(layer, args, output):
                    after = output[0] if isinstance(output, tuple) else output
                    diff = 1 - F.cosine_similarity(args[0].float(), after.float(), dim=-1)
                    if component == "decoder":
                        diff = diff[valid]
                    scores[i][group].append(diff.mean().item())
                return hook
            handles = [blocks[i].register_forward_hook(capture(i)) for i in scores]
            try:
                with bypass(model, {component: removed}):
                    base[group].append(model(**inputs, use_cache=False).loss.item())
            finally:
                for h in handles:
                    h.remove()
        cosine = {i: mean(mean(values) for values in groups.values()) for i, groups in scores.items()}
        base_loss = mean(mean(values) for values in base.values())
        delta = {}
        for i in sorted(cosine, key=cosine.get)[:shortlist]:
            losses = defaultdict(list)
            with bypass(model, {component: removed + [i]}):
                for group, inputs in batches:
                    losses[group].append(model(**inputs, use_cache=False).loss.item())
            delta[i] = mean(mean(values) for values in losses.values()) - base_loss
        chosen = min(delta, key=delta.get)
        rounds.append({"cosine": cosine, "base_ce": base_loss, "single_skip_delta_ce": delta, "chosen": chosen})
        removed.append(chosen)
    return {"removed": sorted(removed), "rounds": rounds}


@torch.inference_mode()
def fingerprint(model, batch, forced_token=None):
    """Retain CPU features, last prefill logits, a token and one cached-step logit vector."""
    inputs = {k: v for k, v in batch.items() if k not in ("labels", "use_cache", "return_dict")}
    visual, _ = towers(model)
    capture = []
    handle = visual.merger.register_forward_hook(lambda mod, args, output: capture.append(output.detach().float().cpu()))
    try:
        out = model(**inputs, use_cache=True)
        logits = out.logits[:, -1].detach().float().cpu()
        token = logits.argmax(-1, keepdim=True) if forced_token is None else forced_token
        length = inputs["input_ids"].shape[1]
        device = inputs["input_ids"].device
        attn = inputs.get("attention_mask", torch.ones_like(inputs["input_ids"]))
        stepped = model(input_ids=token.to(device), attention_mask=F.pad(attn, (0, 1), value=1),
                        past_key_values=out.past_key_values, cache_position=torch.tensor([length], device=device),
                        use_cache=True)
        return {"vision": capture[0], "prefill": logits, "cached_step": stepped.logits[:, -1].detach().float().cpu(),
                "token": token.cpu()}
    finally:
        handle.remove()


@torch.inference_mode()
def verify_parity(model, batch, mask):
    """Measure full-model reproducibility first; return physically pruned model IN PLACE."""
    model.eval()
    first = fingerprint(model, batch)
    control = fingerprint(model, batch, first["token"])
    keys = ("vision", "prefill", "cached_step")
    control_diff = {k: (first[k] - control[k]).abs().max().item() for k in keys}
    # Full repeats establish an absolute tolerance before measuring masked-vs-compact.
    tolerance = {k: max(1e-6, 2 * v) for k, v in control_diff.items()}
    with bypass(model, mask):
        reference = fingerprint(model, batch)
    keep = apply_pruning(model, mask)
    compact = fingerprint(model, batch, reference["token"])
    delta = {k: (compact[k] - reference[k]).abs().max().item() for k in keys}
    return {"kept_old_indices": keep, "control_max_abs": control_diff, "tolerance": tolerance,
            "max_abs": delta, "passed": all(delta[k] <= tolerance[k] for k in keys),
            "next_token_equal": compact["prefill"].argmax(-1).equal(reference["prefill"].argmax(-1))}
