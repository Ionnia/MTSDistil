"""Recover a truncated full CE download using GGUF headers and PEFT factors.

Publish a file locally only if its entire SHA-256 matches the original export.
"""

import argparse
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from export_hf import tensor_header
from trained_export import CE, SCALE, file_hash, read, reference_table, table
from verify_lora import METRICS, adapter_path, factors


def restore(component, header_file, work, adapter, start, header, manifest):
    vision = component == "vision"
    output = work / f"{component}-f16.gguf"
    expected = manifest[output.name]
    # The first 6 MiB cover even the decoder header including its vocabulary.
    # Any weight bytes copied here are overwritten below.
    with header_file.open("rb") as src, output.open("xb") as dst:
        dst.write(src.read(6 << 20))
        dst.truncate(expected["bytes"])
    target = table(component, output, True)
    source, reference = reference_table(component, True)
    if target.keys() != reference.keys():
        raise ValueError("GGUF header does not match the reference")
    with source.open("rb") as stream, output.open("r+b") as out:
        cache = {}
        for name, (offset, size, typ) in target.items():
            other, count, dtype = reference[name]
            if (size, typ) != (count, dtype):
                raise ValueError(f"Tensor type or size mismatch for {name}")
            out.seek(offset)
            stream.seek(other)
            match = re.fullmatch(r"(?:v\.)?blk\.(\d+)\.attn_([qkv])\.weight", name)
            if match and (vision or match[2] != "k"):
                layer, proj = match[1], match[2]
                if vision:
                    if layer not in cache:
                        cache[layer] = list(
                            factors(header, start, adapter, f"visual.blocks.{layer}.attn.qkv")
                        )
                    a, b = cache[layer]
                    b = np.split(b, 3)["qkv".index(proj)]
                else:
                    a, b = factors(
                        header, start, adapter, f"language_model.layers.{layer}.self_attn.{proj}_proj"
                    )
                data = np.frombuffer(stream.read(size), dtype="<f2").reshape(b.shape[0], a.shape[1])
                update = (2 * np.einsum("ik,kj->ij", b, a)).astype("<f2")
                out.write((data + update).tobytes())
            elif typ == 0:
                data = np.frombuffer(stream.read(size), dtype="<f4").astype("<f2").astype("<f4")
                out.write(data.tobytes())
            else:
                remaining = size
                while remaining:
                    buf = stream.read(min(remaining, 1 << 20))
                    if not buf:
                        raise EOFError(name)
                    out.write(buf)
                    remaining -= len(buf)
    digest = file_hash(output)
    print(component, digest, flush=True)
    if digest != expected["sha256"]:
        raise ValueError(f"{component} SHA-256 differs from the cloud export")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decoder_header", type=Path)
    parser.add_argument("vision_header", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--scale12k", action="store_true")
    args = parser.parse_args()
    exp = SCALE if args.scale12k else CE
    args.output = args.output or exp.source
    args.metrics = args.metrics or (exp.source.parent if args.scale12k else METRICS)
    manifest = read(exp.metrics / "export.json")
    adapter = adapter_path(args.metrics, exp)
    with adapter.open("rb") as stream:
        header, start = tensor_header(stream)
    args.output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output) as work:
        outputs = []
        for component, file in (("decoder", args.decoder_header), ("vision", args.vision_header)):
            outputs.append(restore(component, file, Path(work), adapter, start, header, manifest))
        if header:
            raise ValueError("Unconsumed adapter factors")
        for path in outputs:
            os.link(path, args.output / path.name)


if __name__ == "__main__":
    main()
