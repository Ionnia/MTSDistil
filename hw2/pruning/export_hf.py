"""Stream a physically pruned HF checkpoint from the original Qwen2-VL safetensors shards."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
from tempfile import TemporaryDirectory


def tensor_header(stream):
    header_bytes, = struct.unpack("<Q", stream.read(8))
    if header_bytes > 100_000_000:
        raise ValueError("Invalid safetensors header size")
    header = json.loads(stream.read(header_bytes))
    header.pop("__metadata__", None)
    return header, 8 + header_bytes


def transfer(stream, start, size, dst=None):
    stream.seek(start)
    digest = hashlib.sha256()
    while size:
        chunk = stream.read(min(size, 1024 * 1024))
        if not chunk:
            raise EOFError("Incomplete safetensors payload")
        if dst:
            dst.write(chunk)
        digest.update(chunk)
        size -= len(chunk)
    return digest.hexdigest()


def export(source, target, mask):
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((source / "config.json").read_text())
    if cfg["model_type"] != "qwen2_vl":
        raise ValueError("Supports Qwen2-VL only")
    lang = cfg.get("text_config", cfg)
    depths = {"vision": cfg["vision_config"]["depth"], "decoder": lang["num_hidden_layers"]}
    maps = {}
    for kind, n in depths.items():
        removed = mask.get(kind, [])
        if len(removed) != len(set(removed)) or not set(removed) <= set(range(n)):
            raise ValueError(f"Invalid {kind} mask")
        kept = [i for i in range(n) if i not in removed]
        if not kept:
            raise ValueError("Empty tower")
        maps[kind] = {old: new for new, old in enumerate(kept)}
    cfg["vision_config"]["depth"] = len(maps["vision"])
    lang["num_hidden_layers"] = len(maps["decoder"])
    if "max_window_layers" in lang:
        lang["max_window_layers"] = min(lang["max_window_layers"], lang["num_hidden_layers"])
    if "layer_types" in lang:
        lang["layer_types"] = [lang["layer_types"][old] for old in maps["decoder"]]
    patterns = {"vision": re.compile(r"((?:model\.)?visual\.blocks\.)(\d+)(\..+)"),
                "decoder": re.compile(r"(model\.(?:language_model\.)?layers\.)(\d+)(\..+)")}
    seen = {kind: set() for kind in depths}
    with TemporaryDirectory(dir=target.parent) as temp, ExitStack() as stack:
        folder = Path(temp) / "output"
        folder.mkdir()
        inputs, metadata, cursor = {}, {}, 0
        for path in sorted(source.glob("*.safetensors")):
            stream = stack.enter_context(path.open("rb"))
            header, offset = tensor_header(stream)
            for name, item in header.items():
                new = name
                for kind, regex in patterns.items():
                    if match := regex.fullmatch(name):
                        index = int(match[2])
                        seen[kind].add(index)
                        new = f"{match[1]}{maps[kind][index]}{match[3]}" if index in maps[kind] else None
                        break
                if new is None:
                    continue
                if new in inputs:
                    raise ValueError(f"Duplicate tensor {new}")
                a, b = item["data_offsets"]
                inputs[new] = (stream, offset + a, b - a)
                metadata[new] = {**item, "data_offsets": [cursor, cursor + b - a]}
                cursor += b - a
        if any(seen[kind] != set(range(n)) for kind, n in depths.items()):
            raise ValueError("Missing layers in source checkpoint")
        weights = folder / "model.safetensors"
        hdr = json.dumps({"__metadata__": {"format": "pt"}, **metadata}, separators=(",", ":")).encode()
        hdr += b" " * (-len(hdr) % 8)
        with weights.open("wb") as stream:
            stream.write(struct.pack("<Q", len(hdr)))
            stream.write(hdr)
            hashes = {name: transfer(*values, dst=stream) for name, values in inputs.items()}
        with weights.open("rb") as stream:
            tensors, offset = tensor_header(stream)
            for name, item in tensors.items():
                start, end = item["data_offsets"]
                if transfer(stream, offset + start, end - start) != hashes[name]:
                    raise ValueError(f"Unexpected tensor contents {name}")
        # Copy only processor/config/license assets. Never copy a second model or
        # original shard index pointing at weights that are no longer present.
        for name in ["generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                     "merges.txt", "chat_template.json", "chat_template.jinja", "preprocessor_config.json", "LICENSE"]:
            if (source / name).is_file():
                shutil.copyfile(source / name, folder / name)
        (folder / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        with weights.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        folder.rename(target)
    return {"mask": mask, "shape_depths": depths, "new_depths": {k: len(v) for k, v in maps.items()},
            "survivors_sha256_verified": len(metadata), "tensor_bytes": cursor,
            "weights_sha256": digest, "weights_bytes": (target / "model.safetensors").stat().st_size}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("target", type=Path)
    cli.add_argument("--mask", required=True, type=Path, help='JSON object with vision and decoder index lists')
    args = cli.parse_args()
    print(json.dumps(export(args.source, args.target, json.loads(args.mask.read_text())), indent=2))
