"""Remove Qwen2-VL residual blocks by streaming GGUF payloads; verify every survivor."""
import argparse
from contextlib import contextmanager
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantize import QUANTIZER, file_hash
from verify_blocks import GGUFParams

DEPTH_KEYS = {"vision": "clip.vision.block_count", "decoder": "qwen2vl.block_count"}
PREFIXES = {"vision": "v.blk.", "decoder": "blk."}


def library():
    lib = ct.CDLL(str(QUANTIZER.parent / "libggml-base.dylib"))
    ptr, number, name, size = ct.c_void_p, ct.c_int64, ct.c_char_p, ct.c_size_t
    for method, args, result in (
        ("gguf_init_from_file", [name, GGUFParams], ptr), ("gguf_init_empty", [], ptr),
        ("gguf_free", [ptr], None), ("ggml_free", [ptr], None),
        ("gguf_get_n_tensors", [ptr], number), ("gguf_get_tensor_name", [ptr, number], name),
        ("gguf_get_tensor_offset", [ptr, number], size), ("gguf_get_tensor_size", [ptr, number], size),
        ("gguf_get_tensor_type", [ptr, number], ct.c_int), ("gguf_get_data_offset", [ptr], size),
        ("gguf_find_key", [ptr, name], number), ("gguf_get_val_u32", [ptr, number], ct.c_uint32),
        ("gguf_set_val_u32", [ptr, name, ct.c_uint32], None), ("gguf_set_kv", [ptr, ptr], None),
        ("ggml_get_tensor", [ptr, name], ptr), ("ggml_set_name", [ptr, name], ptr),
        ("gguf_add_tensor", [ptr, ptr], None), ("gguf_get_alignment", [ptr], ct.c_uint32),
        ("gguf_write_to_file", [ptr, name, ct.c_bool], ct.c_bool),
    ):
        fn = getattr(lib, method)
        fn.argtypes, fn.restype = args, result
    return lib


@contextmanager
def opened(lib, path):
    # no_alloc=True reads metadata and shapes; weights always remain on disk.
    tensors = ct.c_void_p()
    params = GGUFParams(True, ct.cast(ct.byref(tensors), ct.c_void_p))
    ctx = lib.gguf_init_from_file(os.fsencode(path), params)
    if not ctx:
        raise ValueError(f"Invalid GGUF {path}")
    try:
        yield ctx, tensors
    finally:
        lib.gguf_free(ctx)
        lib.ggml_free(tensors)


def tensor_table(lib, ctx):
    start = lib.gguf_get_data_offset(ctx)
    return {lib.gguf_get_tensor_name(ctx, i).decode():
            (start + lib.gguf_get_tensor_offset(ctx, i), lib.gguf_get_tensor_size(ctx, i),
             lib.gguf_get_tensor_type(ctx, i)) for i in range(lib.gguf_get_n_tensors(ctx))}


def depth(lib, ctx, key):
    index = lib.gguf_find_key(ctx, key.encode())
    if index < 0:
        raise ValueError(f"Missing {key}")
    return lib.gguf_get_val_u32(ctx, index)


def payload(stream, offset, size, dst=None):
    stream.seek(offset)
    digest = hashlib.sha256()
    while size:
        data = stream.read(min(size, 1024 * 1024))
        if not data:
            raise EOFError("Truncated GGUF payload")
        if dst:
            dst.write(data)
        digest.update(data)
        size -= len(data)
    return digest.hexdigest()


def export(source, destination, component, removed):
    lib = library()
    key, prefix = DEPTH_KEYS[component], PREFIXES[component]
    pattern = re.compile(re.escape(prefix) + r"(\d+)\.(.+)")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.resolve() == source.resolve():
        raise ValueError("Output must differ from input")
    with tempfile.NamedTemporaryFile(dir=destination.parent) as temporary, opened(lib, source) as (src, tensors):
        old = tensor_table(lib, src)
        n = depth(lib, src, key)
        original_ids = {int(m[1]) for name in old if (m := pattern.fullmatch(name))}
        if original_ids != set(range(n)) or len(set(removed)) != len(removed) or not set(removed) <= original_ids:
            raise ValueError("Invalid layer inventory or removed mask")
        kept = sorted(original_ids - set(removed))
        if not kept:
            raise ValueError("Empty model")
        by_old = {i: j for j, i in enumerate(kept)}
        names = {}
        compact = lib.gguf_init_empty()
        try:
            lib.gguf_set_kv(compact, src)
            lib.gguf_set_val_u32(compact, key.encode(), len(kept))
            for name in old:
                match = pattern.fullmatch(name)
                if match and int(match[1]) not in by_old:
                    continue
                new = f"{prefix}{by_old[int(match[1])]}.{match[2]}" if match else name
                tensor = lib.ggml_get_tensor(tensors, name.encode())
                if not tensor:
                    raise KeyError(name)
                lib.ggml_set_name(tensor, new.encode())
                lib.gguf_add_tensor(compact, tensor)
                lib.ggml_set_name(tensor, name.encode())
                names[new] = name
            if not lib.gguf_write_to_file(compact, os.fsencode(temporary.name), True):
                raise OSError("Failed to serialize GGUF metadata")
            alignment = lib.gguf_get_alignment(compact)
        finally:
            lib.gguf_free(compact)
        # GGUFWriter pads every tensor, including the last one. Header serializer already
        # padded the beginning of the data section. Read/write at most 1 MiB per step.
        digests = {}
        with source.open("rb") as f, open(temporary.name, "ab") as out:
            for new, name in names.items():
                offset, size, _ = old[name]
                digests[new] = payload(f, offset, size, out)
                out.write(bytes(-size % alignment))
        with opened(lib, temporary.name) as (ctx, _), open(temporary.name, "rb") as out:
            compact_table = tensor_table(lib, ctx)
            if compact_table.keys() != names.keys() or depth(lib, ctx, key) != len(kept):
                raise ValueError("Exported metadata differs from the intended topology")
            for new, (offset, size, typ) in compact_table.items():
                if (size, typ) != old[names[new]][1:] or payload(out, offset, size) != digests[new]:
                    raise ValueError(f"Payload or tensor type changed: {new}")
        # Preserve the verified file by linking before the temporary file is closed.
        # link fails if the requested destination already exists.
        os.link(temporary.name, destination)
    return {"component": component, "depth_key": key, "input_depth": n, "output_depth": len(kept),
            "removed": sorted(removed), "kept_old_indices_in_new_order": kept,
            "input_tensors": len(old), "output_tensors": len(names), "verified_tensor_payloads": len(digests),
            "input_bytes": source.stat().st_size, "output_bytes": destination.stat().st_size,
            "input_sha256": file_hash(source), "output_sha256": file_hash(destination)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--component", choices=DEPTH_KEYS, required=True)
    cli.add_argument("--remove", nargs="*", type=int, required=True)
    args = cli.parse_args()
    print(json.dumps(export(args.source, args.output, args.component, args.remove), indent=2))
