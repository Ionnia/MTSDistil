"""Парное сравнение F16 и локальной Q8_0 на одинаковых рукописных строках."""
import argparse
import gzip
import json
import platform
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import PIL

from quantize import F16, MODELS, ROOT, file_hash

sys.path.insert(0, str(ROOT / "hw1/experiments"))
import run as ocr


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def design(samples):
    # Разбиваем внутри каждой пары (страница, тип строки), до получения ответов.
    # В первой половине F16 запускается раньше Q8, во второй порядок обратный.
    rng = random.Random(42)
    strata = defaultdict(list)
    for sample in samples:
        page = sample[0].stem.rsplit("-", 1)[0]
        strata[page, sample[2]].append(sample)
    first, second, repeat = [], [], []
    for group in strata.values():
        rng.shuffle(group)
        first.extend(group[::2])
        second.extend(group[1::2])
        repeat.extend(group[:2])
    for block in (first, second, repeat):
        rng.shuffle(block)
    return [("first", first, ("fp16", "q8")), ("second", second, ("q8", "fp16")),
            ("repeat", repeat, ("q8", "fp16"))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / ".local" /
                        ("hw2-" + datetime.now().strftime("%Y%m%d-%H%M%S")))
    parser.add_argument("--data", type=Path, default=ROOT / "data/lines")
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("Этот протокол использует Metal и ru_maxrss в байтах на macOS")
    quantization = json.loads((MODELS / "quantization.json").read_text())
    for stem in F16:
        for kind, key in [("f16", "source_sha256"), ("Q8_0", "output_sha256")]:
            if file_hash(MODELS / f"{stem}-{kind}.gguf") != quantization["files"][stem][key]:
                raise ValueError(f"Неверная контрольная сумма {stem}, {kind}")
    # Переиспользуем сервер, обработку изображения, таймер и метрики из ДЗ1.
    # Единственная замена в стенде — каталог с только что изготовленными весами.
    ocr.MODELS = MODELS
    samples = ocr.load_samples(args.data)
    if any(not sample[3] for sample in samples):
        raise ValueError("Каждой строке нужен непустой эталон")
    blocks = design(samples)
    args.out.mkdir(parents=True, exist_ok=False)
    warmup = ROOT / ".local/smoke"
    ocr.make_smoke(warmup)
    write_json(args.out / "manifest.json", {
        "date": datetime.now().astimezone().isoformat(), "macOS": platform.mac_ver()[0],
        "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
        "python": platform.python_version(), "pillow": PIL.__version__, "prompt": ocr.SYSTEM,
        "runtime": ocr.BUILD, "runtime_sha256": file_hash(ocr.BINARY),
        "quantization": quantization, "max_tokens": 128, "seed": 42,
        "blocks": {block: {"configs": configs, "images": [s[1] for s in subset]}
                   for block, subset, configs in blocks},
        "samples": {rel: {"image_sha256": file_hash(path), "reference_sha256": file_hash(path.with_suffix(".md"))}
                    for path, rel, _, _ in samples},
    })
    for stem in F16:
        with (MODELS / f"{stem}.log").open("rb") as src, gzip.open(args.out / f"{stem}.log.gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
    print(args.out, flush=True)
    for block, subset, configs in blocks:
        folder = args.out / block
        folder.mkdir()
        with (folder / "predictions.jsonl").open("w") as predictions:
            for config in configs:
                metrics = ocr.benchmark(config, subset, folder, predictions, 1, 128, warmup / "text/sample.png")
                write_json(folder / f"{config}.json", metrics)
                # Сохраняем исходные логи: по ним можно отдельно проверить число
                # визуальных токенов, использование Metal и время генерации токенов.
                log = folder / f"{config}.log"
                with log.open("rb") as src, gzip.open(log.with_suffix(".log.gz"), "wb") as dst:
                    shutil.copyfileobj(src, dst)
                log.unlink()


if __name__ == "__main__":
    main()
