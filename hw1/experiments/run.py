"""Local Qwen2-VL line recognition benchmark on macOS."""
import argparse
import base64
import hashlib
import io
import json
import os
import platform
import re
import socket
import statistics
import subprocess
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageFont, ImageOps

HOMEWORK = Path(__file__).resolve().parents[1]
ROOT = HOMEWORK.parent
BUILD = "b13083"
BINARY = ROOT / ".local" / f"llama-{BUILD}" / "llama-server"
MODELS = ROOT / ".local/models"
SYSTEM = ("Перепиши ровно одну строку с изображения. Сохрани язык, регистр, знаки "
          "и структуру Markdown. Математику запиши в LaTeX между одиночными "
          "знаками доллара. Выведи только расшифровку, без пояснений.")
LARGE = (1260, 140)
SMALL = (896, 112)
# language weights, vision weights, image size, reuse text prefix
CONFIGS = {
    "fp16": ("f16", "f16", LARGE, False),
    "q8": ("Q8_0", "Q8_0", LARGE, False),
    "q8-small": ("Q8_0", "Q8_0", SMALL, False),
    "q8-small-cache": ("Q8_0", "Q8_0", SMALL, True),
    "q4-small": ("Q4_K_M", "Q8_0", SMALL, False),
}
FORMATS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}


def make_smoke(folder):
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 66)
    for group, label, ref in [("text", "Сумма равна пяти", "Сумма равна пяти"),
                              ("formula", "x + y = 5", "$x + y = 5$")]:
        path = folder / group / "sample.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", LARGE, "white")
        ImageDraw.Draw(image).text((35, 22), label, fill="black", font=font)
        image.save(path)
        path.with_suffix(".md").write_text(ref, encoding="utf-8")


def load_samples(folder):
    samples = []
    for image in sorted(folder.rglob("*")):
        if not image.is_file() or image.suffix.lower() not in FORMATS:
            continue
        relative = image.relative_to(folder)
        reference = image.with_suffix(".md")
        label = reference.read_text(encoding="utf-8").strip() if reference.exists() else None
        samples.append((image, str(relative), relative.parts[0] if len(relative.parts) > 1 else "text", label))
    if not samples:
        raise SystemExit(f"Нет изображений в {folder}. Положите туда строки или запустите с --smoke.")
    return samples


def image_url(path, size):
    with Image.open(path) as raw:
        rgba = ImageOps.exif_transpose(raw).convert("RGBA")
        white = Image.new("RGB", rgba.size, "white")
        white.paste(rgba, mask=rgba.getchannel("A"))
        image = ImageOps.pad(white, size, method=Image.Resampling.LANCZOS, color="white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def distance(lhs, rhs):
    prev = list(range(len(rhs) + 1))
    for i, a in enumerate(lhs, 1):
        row = [i]
        for j, b in enumerate(rhs, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (a != b)))
        prev = row
    return prev[-1]


def normalize(text):
    return unicodedata.normalize("NFC", text.strip())


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_ready(proc, url):
    for _ in range(720):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited ({proc.returncode})")
        try:
            with urlopen(url + "/health", timeout=2) as response:
                if json.load(response).get("status") == "ok":
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(0.25)
    raise RuntimeError("llama-server startup timed out")


def completion(url, content, cache, limit, start):
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
            "temperature": 0, "stream": True, "max_tokens": limit,
            "stream_options": {"include_usage": True}, "cache_prompt": cache, "seed": 42}
    request = Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json", "Accept": "text/event-stream"})
    text = ""
    first = finish = None
    usage = {}
    with urlopen(request, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            value = line[5:].strip()
            if value == b"[DONE]":
                break
            event = json.loads(value)
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                piece = choice.get("delta", {}).get("content") or ""
                text += piece
                if first is None and text.strip():
                    first = time.perf_counter() - start
                finish = choice.get("finish_reason") or finish
    if finish is None:
        raise RuntimeError("Incomplete response stream")
    return {"prediction": text, "first_s": first, "total_s": time.perf_counter() - start,
            "finish_reason": finish, "usage": usage}


def caption(url, path, size, cache, limit):
    start = time.perf_counter()
    content = [{"type": "image_url", "image_url": {"url": image_url(path, size)}}]
    return completion(url, content, cache, limit, start)


def benchmark(name, samples, output, prediction_file, repeat, limit, warm_image):
    language, vision, size, cache = CONFIGS[name]
    expected = size[0] * size[1] // (28 * 28)
    weights = MODELS / f"Qwen2-VL-2B-Instruct-{language}.gguf"
    projector = MODELS / f"mmproj-Qwen2-VL-2B-Instruct-{vision}.gguf"
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    args = [str(BINARY), "-m", str(weights), "--mmproj", str(projector),
            "--host", "127.0.0.1", "--port", str(port), "-np", "1", "-c", "2048",
            "--offline", "--no-webui", "--cors-origins", "localhost", "-lv", "4", "-ngl", "99", "--cache-ram", "0", "--image-min-tokens", str(expected),
            "--image-max-tokens", str(expected)]
    rows = []
    log_path = output / f"{name}.log"
    print(f"{name} • {size[0]}×{size[1]}", flush=True)
    peak_rss = None
    with log_path.open("w") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(proc, url)
            caption(url, warm_image, size, False, 2)
            for run in range(repeat):
                for path, relative, group, reference in samples:
                    if cache:
                        # A text-only request primes the shared template and system instruction.
                        # Reset before each sample so identical images cannot be reused.
                        completion(url, "Прогрев.", False, 1, time.perf_counter())
                    row = caption(url, path, size, cache, limit)
                    cached = row["usage"].get("prompt_tokens_details", {}).get("cached_tokens")
                    if cached is None or (cached > 0) != cache:
                        raise RuntimeError(f"Unexpected prefix cache state: {cached}. See {log_path}")
                    row.update(config=name, repeat=run + 1, image=relative, group=group, reference=reference)
                    if reference is not None:
                        ref, pred = normalize(reference), normalize(row["prediction"])
                        row.update(edits=distance(ref, pred), characters=len(ref), exact=(ref == pred))
                    rows.append(row)
                    prediction_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    prediction_file.flush()
        finally:
            if proc.poll() is None:
                proc.terminate()
                _, status, usage = os.wait4(proc.pid, 0)
                proc.returncode = os.waitstatus_to_exitcode(status)
                peak_rss = usage.ru_maxrss
    batches = [int(n) for n in re.findall(r"decoding image batch 1/1, n_tokens_batch = (\d+)",
                                          log_path.read_text())]
    if batches != [expected] * (len(rows) + 1):
        raise RuntimeError(f"Unexpected image token counts: {batches}. See {log_path}")
    texts = [r for r in rows if r["group"] == "text" and "edits" in r]
    formulas = [r for r in rows if r["group"] == "formula" and "exact" in r]
    chars = sum(r["characters"] for r in texts)
    first = [r["first_s"] for r in rows if r["first_s"] is not None]
    return {"config": name, "size": size, "image_tokens": expected,
            "weights_bytes": weights.stat().st_size + projector.stat().st_size,
            "server_peak_rss_bytes": peak_rss, "requests": len(rows),
            "median_first_s": statistics.median(first) if first else None,
            "median_total_s": statistics.median(r["total_s"] for r in rows),
            "empty_outputs": sum(not r["prediction"].strip() for r in rows),
            "truncated": sum(r["finish_reason"] == "length" for r in rows),
            "text_cer": sum(r["edits"] for r in texts) / chars if chars else None,
            "text_scored": len(texts), "formula_scored": len(formulas),
            "formula_exact": statistics.mean(r["exact"] for r in formulas) if formulas else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/lines")
    parser.add_argument("--smoke", action="store_true", help="Use two synthetic printed lines")
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    if args.repeat < 1 or not 1 <= args.max_tokens <= 1024:
        parser.error("repeat must be positive and max-tokens must be 1–1024")
    if not BINARY.exists():
        parser.error("Сначала запустите hw1/experiments/setup.sh")
    smoke = ROOT / ".local/smoke"
    make_smoke(smoke)
    samples = load_samples(smoke if args.smoke else args.data)
    label = "smoke" if args.smoke else "handwriting"
    out = HOMEWORK / "results" / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-" + label)
    out.mkdir(parents=True)
    print(out, flush=True)
    metadata = {"runtime": BUILD, "chip": subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "macOS": platform.mac_ver()[0], "prompt": SYSTEM, "smoke": args.smoke,
        "configs": args.configs, "max_tokens": args.max_tokens, "repeat": args.repeat,
        "images": {name: hashlib.sha256(path.read_bytes()).hexdigest() for path, name, _, _ in samples}}
    (out / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    summary = []
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as predictions:
        for name in args.configs:
            result = benchmark(name, samples, out, predictions, args.repeat, args.max_tokens, smoke / "text/sample.png")
            summary.append(result)
            (out / "summary.json").write_text(json.dumps(summary, indent=2))
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
