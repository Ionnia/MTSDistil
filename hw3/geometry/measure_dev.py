"""Run the fixed paired dev experiment, serially and under the HW2 memory guard."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile
import time

from PIL import Image, __version__ as pillow

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "session"))
from measure import MODELS, ROOT, TRAINED, file_hash, load_data, ocr, read, weights, write_json
from report import lines, require
from replay import markdown, normalize
from mac_guard import snapshot

MANIFEST = read(TRAINED / "ce-dev/manifest.json")
MODELS_Q8 = weights(MANIFEST, "225-on")
ORDER = [("first", 225), ("first", 180), ("second", 180), ("second", 225)]
GRIDS = [(20, 9), (30, 6), (36, 5), (45, 4), (60, 3)]
EXTRA = ROOT / "hw2/training/results/scale12k/dev-extra.jsonl"
EXTRA_ORDER = [(name, mode) for name in "ABCD"
               for mode in ((225, "hybrid") if name in "AD" else ("hybrid", 225))]


def extra_manifest():
    rows = lines(EXTRA)
    samples = {r["id"]: r for r in rows}
    require(len(rows) == len(samples) == 384 and all(r["split"] == "dev-extra" for r in rows), EXTRA)
    blocks = {k: {"images": []} for k in "ABCD"}
    for group in ("text", "formula", "mixed"):
        names = [r["id"] for r in rows if r["group"] == group]
        require(len(names) == 128, group)
        for i, block in enumerate(blocks.values()):
            block["images"].extend(names[i::4])
    rng = random.Random(42)
    for block in blocks.values():
        rng.shuffle(block["images"])
    return dict(samples=samples, blocks=blocks, sha256=file_hash(EXTRA))


def selected(size, mode):
    if mode == "hybrid":
        return 225 if 2*size[0] <= 9*size[1] else 180
    return mode


def canvas(size, budget):
    if selected(size, budget) == 225:
        return ocr.LARGE
    width, height = size
    # Compare the two scale bounds with a common denominator W*H.
    x, y = max(GRIDS, key=lambda grid: min(grid[0] * height, grid[1] * width))
    return 28 * x, 28 * y


def inputs(extra=False):
    if extra:
        path = ROOT / ".local/hw-public-12k/dev-extra.jsonl"
        require(file_hash(path) == file_hash(EXTRA), path)
        return {key: sample[0] for key, sample in load_data(path, "dev-extra").items()}
    path = ROOT / ".local/hw-public-expanded/dev.jsonl"
    require(file_hash(path) == MANIFEST["public_dev_sha256"], path)
    dev = load_data(path)
    require(set(dev) == set(MANIFEST["samples"]), path)
    for key, (image, _, group, ref) in dev.items():
        require(MANIFEST["samples"][key] == dict(image_sha256=file_hash(image),
                                                  group=group, reference=ref), key)
    return {key: sample[0] for key, sample in dev.items()}


def arguments(budget, port):
    decoder, vision = sorted(MODELS_Q8)
    low, high = (180, 225) if budget == "hybrid" else (budget, budget)
    return [str(ocr.BINARY), "-m", str(MODELS / decoder), "--mmproj", str(MODELS / vision),
            "--host", "127.0.0.1", "--port", str(port), "-np", "1", "-c", "2048",
            "--offline", "--no-webui", "--cors-origins", "localhost", "-lv", "4",
            "-ngl", "99", "--cache-ram", "0", "--image-min-tokens", str(low),
            "--image-max-tokens", str(high)]


def worker(folder, block, budget, extra):
    require((block, budget) in (EXTRA_ORDER if extra else ORDER) and
            snapshot()["swapout_pages"] == 0, "preflight")
    manifest = extra_manifest() if extra else MANIFEST
    dev = inputs(extra)
    require(file_hash(ocr.BINARY) == MANIFEST["runtime_sha256"] and ocr.SYSTEM == MANIFEST["prompt"],
            "runtime or prompt")
    for name, expected in MODELS_Q8.items():
        path = MODELS / name
        require(dict(bytes=path.stat().st_size, sha256=file_hash(path)) == expected, path)
    ocr.make_smoke(folder)
    port = ocr.free_port()
    args = arguments(budget, port)
    url = f"http://127.0.0.1:{port}"
    rows = []
    with (folder / "server.log").open("w") as log:
        server = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
        try:
            ocr.wait_ready(server, url)
            warmup = ocr.caption(url, folder / "text/sample.png", canvas(ocr.LARGE, budget), False, 2)
            for i, name in enumerate(manifest["blocks"][block]["images"]):
                start = time.perf_counter()
                with Image.open(dev[name]) as pic:
                    original = pic.size
                size = canvas(original, budget)
                image = ocr.image_url(dev[name], size)
                content = [{"type": "image_url", "image_url": {"url": image}}]
                row = ocr.completion(url, content, i > 0, 128, start)
                result = markdown(normalize(row["prediction"]))
                row.update(total_s=time.perf_counter() - start, markdown=result, image=name,
                           original=original, size=size, sha256=hashlib.sha256(image.encode()).hexdigest())
                rows.append(row)
                if extra and (i + 1) % 32 == 0:
                    print(block, budget, i + 1, "requests", flush=True)
        finally:
            require(server.poll() is None, "server terminated unexpectedly")
            server.terminate()
            _, status, usage = os.wait4(server.pid, 0)
            server.returncode = os.waitstatus_to_exitcode(status)
    write_json(folder / "result.json", dict(
        block=block, budget=budget, args=args, python=platform.python_version(), macOS=platform.mac_ver()[0],
        dev_sha256=manifest["sha256"] if extra else MANIFEST["public_dev_sha256"],
        pillow=pillow, models=MODELS_Q8, runtime=MANIFEST["runtime_sha256"], prompt=ocr.SYSTEM,
        warmup=warmup, rows=rows, rss=usage.ru_maxrss, log=(folder / "server.log").read_text()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        block, mode = args.worker
        return worker(args.out, block, mode if mode == "hybrid" else int(mode), args.extra)
    args.out.mkdir(parents=True, exist_ok=False)
    runs = []
    for block, budget in (EXTRA_ORDER if args.extra else ORDER):
        print(block, budget, flush=True)
        with tempfile.TemporaryDirectory(dir=args.out) as scratch:
            folder = Path(scratch)
            memory = folder / "memory.jsonl"
            command = [sys.executable, ROOT / "hw2/mac_guard.py", memory,
                       sys.executable, __file__, folder, "--worker", block, str(budget)]
            subprocess.run(command + (["--extra"] if args.extra else []), check=True)
            runs.append(dict(read(folder / "result.json"), memory=lines(memory)))
        raw = json.dumps(runs, ensure_ascii=False).encode()
        (args.out / "evidence.json.gz").write_bytes(gzip.compress(raw, mtime=0))


if __name__ == "__main__":
    main()
