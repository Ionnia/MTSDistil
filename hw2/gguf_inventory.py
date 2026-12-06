"""Report tensor counts and exact payload bytes by GGML type, reading GGUF headers."""
import argparse
from collections import Counter
import ctypes as ct
import json
import os
from pathlib import Path

from quantize import QUANTIZER
from verify_blocks import GGUFParams


def inventory(files):
    lib = ct.CDLL(str(QUANTIZER.parent / "libggml-base.dylib"))
    ctx_type = ct.c_void_p
    index = ct.c_int64
    for name, signature, result in [
        ("gguf_init_from_file", [ct.c_char_p, GGUFParams], ctx_type),
        ("gguf_get_n_tensors", [ctx_type], index),
        ("gguf_get_tensor_type", [ctx_type, index], ct.c_int),
        ("gguf_get_tensor_size", [ctx_type, index], ct.c_size_t),
        ("ggml_type_name", [ct.c_int], ct.c_char_p), ("gguf_free", [ctx_type], None),
    ]:
        function = getattr(lib, name)
        function.argtypes, function.restype = signature, result
    report = {}
    for path in sorted(files):
        ctx = lib.gguf_init_from_file(os.fsencode(path), GGUFParams(True, None))
        if not ctx:
            raise ValueError(path)
        counts, sizes = Counter(), Counter()
        try:
            for i in range(lib.gguf_get_n_tensors(ctx)):
                name = lib.ggml_type_name(lib.gguf_get_tensor_type(ctx, i)).decode()
                counts[name] += 1
                sizes[name] += lib.gguf_get_tensor_size(ctx, i)
        finally:
            lib.gguf_free(ctx)
        size = path.stat().st_size
        report[path.name] = {"total_bytes": size, "metadata_and_padding_bytes": size - sum(sizes.values()),
                             "tensors": counts, "tensor_bytes": sizes}
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("gguf", type=Path, nargs="+")
    args = cli.parse_args()
    print(json.dumps(inventory(args.gguf), indent=2))
