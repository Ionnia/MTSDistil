"""Посттренировочная квантизация Qwen2-VL-2B и его визуального энкодера."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".local/models"
MODELS = ROOT / ".local/hw2-models"
QUANTIZER = ROOT / ".local/llama-b13083/llama-quantize"
F16 = {
    "Qwen2-VL-2B-Instruct": "ec8b6dc5fd686f12b7d74850561f74b779db67424e477403fc043b98a0f40752",
    "mmproj-Qwen2-VL-2B-Instruct": "ecb20cabcdd8dbc277de06bd6eb980aeb2adfaaba9f199a434e328d205675d03",
}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    MODELS.mkdir(parents=True, exist_ok=True)
    manifest = {"build": "b13083", "type": "Q8_0", "threads": args.threads, "files": {}}
    # Сначала проверяем, что оба исходника принадлежат зафиксированной ревизии GGUF.
    # Готовые Q8-файлы из экспериментов ДЗ1 в этом скрипте не используются.
    for stem, digest in F16.items():
        source = SOURCE / f"{stem}-f16.gguf"
        if file_hash(source) != digest:
            raise ValueError(f"Неверная контрольная сумма {source}")
    with TemporaryDirectory(dir=MODELS) as tmp:
        for stem, digest in F16.items():
            source = SOURCE / f"{stem}-f16.gguf"
            output = Path(tmp) / f"{stem}-Q8_0.gguf"
            log = Path(tmp) / f"{stem}.log"
            # Один и тот же алгоритм применяется к декодеру и к файлу vision.
            # llama.cpp выбирает пригодные весовые матрицы, делит строки на блоки
            # по 32 веса и сохраняет целые int8 со своей FP16-шкалой на блок.
            # Embedding/attention/MLP сжимаются, неподходящие по форме тензоры
            # и одномерные нормы/смещения сохраняют исходный тип.
            with log.open("w") as stream:
                subprocess.run([QUANTIZER, source, output, "Q8_0", str(args.threads)],
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
            manifest["files"][stem] = {
                "source_sha256": digest, "source_bytes": source.stat().st_size,
                "output_sha256": file_hash(output), "output_bytes": output.stat().st_size,
            }
        # Две модели готовы. Держим отдельно от скачанных весов, чтобы можно было
        # проверить по хешам, какие именно файлы прочитал сервер при измерениях.
        for artifact in Path(tmp).iterdir():
            artifact.replace(MODELS / artifact.name)
    for stem in F16:
        link = MODELS / f"{stem}-f16.gguf"
        if not link.exists():
            link.symlink_to(SOURCE / link.name)
    (MODELS / "quantization.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
