"""Verify that all GGUF F16 payloads are a conversion of the surviving HF weights."""

import argparse
import ctypes as ct
import json
import math
from pathlib import Path
import re

import numpy as np

from export_gguf import library, opened, tensor_table
from export_hf import tensor_header

# Names and split conventions from llama.cpp b13083 conversion/qwenvl.py.
LM = {
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
}
VIS = {
    "attn_out": "attn.proj",
    "ln1": "norm1",
    "ln2": "norm2",
    # The pinned projector calls the widening projection ffn_down.
    "ffn_down": "mlp.fc1",
    "ffn_up": "mlp.fc2",
}


def source_key(name):
    """Return HF tensor and optional operation on its axes."""
    if name == "token_embd.weight":
        return "model.embed_tokens.weight", None
    if name == "output_norm.weight":
        return "model.norm.weight", None
    if m := re.fullmatch(r"blk\.(\d+)\.(\w+)\.(weight|bias)", name):
        return f"model.layers.{m[1]}.{LM[m[2]]}.{m[3]}", None
    if m := re.fullmatch(r"v\.blk\.(\d+)\.(\w+)\.(weight|bias)", name):
        if m[2] in ("attn_q", "attn_k", "attn_v"):
            return f"visual.blocks.{m[1]}.attn.qkv.{m[3]}", ("qkv", "qkv".index(m[2][-1]))
        return f"visual.blocks.{m[1]}.{VIS[m[2]]}.{m[3]}", None
    if name.startswith("v.post_ln."):
        return "visual.merger.ln_q." + name.rsplit(".", 1)[1], None
    if name.startswith("mm."):
        return "visual.merger.mlp." + name[3:], None
    if name.startswith("v.patch_embd.weight"):
        return "visual.patch_embed.proj.weight", ("temporal", int(name.endswith(".1")))
    raise KeyError(name)


def converted(stream, start, item, op, target_type):
    dtype = {"F16": "<f2", "BF16": "<u2", "F32": "<f4"}[item["dtype"]]
    target = {0: "<f4", 1: "<f2"}[target_type]
    shape = item["shape"]
    width = np.dtype(dtype).itemsize
    count = math.prod(shape)
    if op and op[0] == "qkv":
        count //= 3
        start += width * count * op[1]
    stream.seek(start)
    if op and op[0] == "temporal":
        # Only the two patch embedding kernels use temporal Conv3D layout.
        raw = np.frombuffer(stream.read(width * count), dtype=dtype).reshape(shape)
        chunks = [raw[:, :, op[1], :, :].reshape(-1)]
    else:

        def read_chunks():
            left = count
            while left:
                n = min(left, 1 << 18)
                raw = stream.read(n * width)
                if len(raw) != n * width:
                    raise EOFError("Truncated HF tensor")
                yield np.frombuffer(raw, dtype=dtype)
                left -= n

        chunks = read_chunks()
    for block in chunks:
        if item["dtype"] == "BF16":
            block = (block.astype("<u4") << 16).view("<f4")
        yield block.astype(target, copy=False).tobytes()


def verify(weights, files):
    lib = library()
    lib.gguf_get_tensor_ne.argtypes = [ct.c_void_p, ct.c_int64]
    lib.gguf_get_tensor_ne.restype = ct.POINTER(ct.c_int64)
    result, seen = {}, set()
    with weights.open("rb") as tensors:
        header, begin = tensor_header(tensors)
        for gguf in files:
            total = 0
            with opened(lib, gguf) as (ctx, _), gguf.open("rb") as stream:
                for i, (gg_name, (offset, size, typ)) in enumerate(tensor_table(lib, ctx).items()):
                    name, op = source_key(gg_name)
                    if name not in header:
                        # Transformers may save with fully qualified wrapper names.
                        name = (
                            "model." + name
                            if name.startswith("visual.")
                            else name.replace("model.", "model.language_model.", 1)
                        )
                    item = header[name]
                    shape = list(item["shape"])
                    if op and op[0] == "qkv":
                        shape[0] //= 3
                    if op and op[0] == "temporal":
                        shape.pop(2)
                    expected = list(reversed(shape)) + [1] * (4 - len(shape))
                    if list(lib.gguf_get_tensor_ne(ctx, i)[:4]) != expected:
                        raise ValueError(f"Shape mismatch: {gg_name}")
                    seen.add(name)
                    stream.seek(offset)
                    nn = 0
                    for block in converted(tensors, begin + item["data_offsets"][0], item, op, typ):
                        if stream.read(len(block)) != block:
                            raise ValueError(
                                f"Floating-point payload differs: {name} -> {gg_name} (byte {nn})"
                            )
                        nn += len(block)
                    if nn != size:
                        raise ValueError(f"Incorrect payload size: {gg_name}")
                    total += size
                count = lib.gguf_get_n_tensors(ctx)
            result[gguf.name] = {"matched_gguf_tensors": count, "matched_payload_bytes": total}
    if seen != header.keys():
        raise ValueError(f"Unused HF tensors: {sorted(header.keys()-seen)}")
    return {"matched_hf_tensors": len(seen), "files": result, "all_float_payloads_identical": True}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("decoder", type=Path)
    cli.add_argument("vision", type=Path)
    a = cli.parse_args()
    print(json.dumps(verify(a.weights, [a.decoder, a.vision]), indent=2))
