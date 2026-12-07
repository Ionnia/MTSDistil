"""One guarded llama.cpp process per block, resolution and cache policy."""
import argparse
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import PIL

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "hw2"), str(HERE.parent)]
from precision_matrix import MODELS, file_hash, load_data, ocr, write_json
from replay import markdown, normalize

TRAINED = ROOT / "hw2/precision/trained"
SOURCE = {"dev": "ce-dev", "test": "test", "retro": "ce-private"}
GRID = ["225-off", "225-on", "128-off", "128-on"]
F16 = "f16-225-off"


def read(path):
    return json.loads(path.read_text())


def design(split, final):
    source = TRAINED / SOURCE[split]
    manifest = read(source / "manifest.json")
    if split == "test":
        configs = [F16, final, f"ce-f16-{final}"]
    else:
        configs = GRID if split == "dev" else [F16, *GRID]
    blocks = {k: {"images": manifest["blocks"][k]["images"],
                  "configs": configs if k == "first" else configs[::-1]} for k in ("first", "second")}
    if split == "dev":
        blocks["repeat"] = {"images": blocks["first"]["images"], "configs": configs[::-1]}
    return manifest, blocks


def weights(manifest, config):
    if config == F16 or config.startswith("ce-f16-"):
        suffix = "-f16.gguf" if config == F16 else "-f16-trained-full.gguf"
        return {k: v for k, v in manifest["models"].items() if k.endswith(suffix)}
    return read(TRAINED / "selection.json")["models"]


def worker(folder, split, block, config):
    manifest, blocks = design(split, config)
    public = ROOT / f".local/hw-public-expanded/{split}.jsonl" if split != "retro" else None
    if public and file_hash(public) != manifest[f"public_{split}_sha256"]:
        raise ValueError("Public dataset changed")
    data = load_data(public, split)
    if set(data) != set(manifest["samples"]):
        raise ValueError("Samples changed")
    for name, (path, _, group, ref) in data.items():
        expected = manifest["samples"][name]
        if (file_hash(path), group, ref) != (expected["image_sha256"], expected["group"], expected["reference"]):
            raise ValueError(name)
    pages = read(TRAINED / SOURCE[split] / "page_index.json") if public else {
        k: Path(k).stem.rsplit("-", 1)[0] for k in data}
    run_block(folder, split, block, config, manifest, blocks[block]["images"], data, pages,
              weights(manifest, config))


def run_block(folder, split, block, config, manifest, images, data, pages, chosen):
    if file_hash(ocr.BINARY) != manifest["runtime_sha256"] or manifest["prompt"] != ocr.SYSTEM:
        raise ValueError("Runtime or prompt changed")
    decoder, vision = [MODELS / k for k in sorted(chosen)]
    for path in (decoder, vision):
        if chosen[path.name] != {"bytes": path.stat().st_size, "sha256": file_hash(path)}:
            raise ValueError(path)
    tokens = int(config.split("-")[-2])
    size = {225: ocr.LARGE, 128: ocr.SMALL}[tokens]
    smoke = ROOT / ".local/smoke"
    ocr.make_smoke(smoke)
    port = ocr.free_port()
    url = f"http://127.0.0.1:{port}"
    args = [str(ocr.BINARY), "-m", str(decoder), "--mmproj", str(vision),
            "--host", "127.0.0.1", "--port", str(port), "-np", "1", "-c", "2048",
            "--offline", "--no-webui", "--cors-origins", "localhost", "-lv", "4",
            "-ngl", "99", "--cache-ram", "0", "--image-min-tokens", str(tokens),
            "--image-max-tokens", str(tokens)]
    meta = dict(config=config, block=block, split=split, size=size, models=chosen, args=args,
                runtime_sha256=manifest["runtime_sha256"], prompt=ocr.SYSTEM,
                macOS=platform.mac_ver()[0], python=platform.python_version(), pillow=PIL.__version__)
    log_path = folder / "server.log"
    with log_path.open("w") as log, (folder / "predictions.jsonl").open("w") as stream:
        start = time.perf_counter()
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
        try:
            ocr.wait_ready(proc, url)
            meta["startup_s"] = time.perf_counter() - start
            meta["warmup"] = ocr.caption(url, smoke / "text/sample.png", size, False, 2)
            for i, key in enumerate(images):
                path, _, group, ref = data[key]
                cache = i > 0 and config.endswith("-on")
                start = time.perf_counter()
                image = ocr.image_url(path, size)
                prepared = time.perf_counter() - start
                content = [{"type": "image_url", "image_url": {"url": image}}]
                row = ocr.completion(url, content, cache, 128, start)
                answer = markdown(normalize(row["prediction"]))
                total = time.perf_counter() - start
                row.update(prepare_s=prepared, sse_s=row["total_s"], total_s=total, markdown=answer,
                           image=key, page=pages[key], group=group, reference=ref, cache_prompt=cache,
                           data_url_sha256=hashlib.sha256(image.encode()).hexdigest())
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
        finally:
            if proc.poll() is None:
                proc.terminate()
                _, status, usage = os.wait4(proc.pid, 0)
                proc.returncode = os.waitstatus_to_exitcode(status)
                meta["server_peak_rss_bytes"] = usage.ru_maxrss
            else:
                raise RuntimeError("Server terminated unexpectedly")
    (folder / "server.log.gz").write_bytes(gzip.compress(log_path.read_bytes(), mtime=0))
    log_path.unlink()
    write_json(folder / "run.json", meta)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=SOURCE)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--worker", nargs=2, metavar=("BLOCK", "CONFIG"), help=argparse.SUPPRESS)
    args = cli.parse_args()
    out = args.out / args.split
    final = read(args.out / "selection.json")["selected"] if args.split != "dev" else None
    _, blocks = design(args.split, final)
    if args.worker:
        block, config = args.worker
        if config not in blocks[block]["configs"]:
            raise ValueError(config)
        return worker(out / block / config, args.split, block, config)
    if args.split != "dev":
        subprocess.run([sys.executable, HERE / "report.py", "--dev-only", "--check",
                        "--out", args.out], check=True)
    for block, spec in blocks.items():
        for config in spec["configs"]:
            folder = out / block / config
            if (folder / "run.json").is_file():
                continue
            print(folder, flush=True)
            folder.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, ROOT / "hw2/mac_guard.py", folder / "memory.jsonl",
                            sys.executable, __file__, args.split, "--out", args.out,
                            "--worker", block, config], check=True)


if __name__ == "__main__":
    main()
