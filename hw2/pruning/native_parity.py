"""Control, graph bypass and physical GGUF parity on the same public calibration image."""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import subprocess

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
FLOAT = ROOT / ".local/pruning/float"
ORIGINAL = ROOT / ".local/models"
DECODER = ORIGINAL / "Qwen2-VL-2B-Instruct-f16.gguf"
VISION = ORIGINAL / "mmproj-Qwen2-VL-2B-Instruct-f16.gguf"
KEYS = ("vision", "prefill", "cached_step")


def compare(left, right, key):
    def read(prefix):
        data = array("f")
        with prefix.with_suffix("." + key).open("rb") as stream:
            data.frombytes(stream.read())
        return data
    base, alt = read(left), read(right)
    if len(base) != len(alt) or not base:
        raise ValueError("Unexpected buffer sizes")
    diff = max(abs(a - b) for a, b in zip(base, alt, strict=True))
    if not math.isfinite(diff):
        raise ValueError("Non-finite output")
    result = {"values": len(base), "max_abs": diff}
    if key != "vision":
        result["argmax_equal"] = max(range(len(base)), key=base.__getitem__) == max(range(len(alt)), key=alt.__getitem__)
    return result


def run(probe, output, image, a, b, vskip="-", dskip="-"):
    with output.with_suffix(".log").open("w") as log:
        subprocess.run([str(x) for x in (probe, a, b, image, output, vskip, dskip)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--report", type=Path, required=True)
    cli.add_argument("--mask", type=Path, default=Path(__file__).with_name("control-mask.json"))
    cli.add_argument("--compact-vision", type=Path, default=FLOAT / "vision-control-v28.gguf")
    cli.add_argument("--compact-decoder", type=Path, default=FLOAT / "decoder-control-d26.gguf")
    args = cli.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    image = args.work / "image.png"
    public = ROOT / ".local/hw-public"
    row = next(r for l in (public / "calib.jsonl").read_text().splitlines() if (r := json.loads(l))["group"] == "formula")
    with Image.open(public / row["image"]) as im:
        ImageOps.pad(im.convert("RGB"), (1260, 140), method=Image.Resampling.LANCZOS, color="white").save(image)
    mask = json.loads(args.mask.read_text())
    probe = ROOT / ".local/pruning/probe"
    base = run(probe, args.work / "baseline", image, DECODER, VISION)
    control = run(probe, args.work / "reexport", image, FLOAT / "decoder-control-full.gguf", FLOAT / "vision-control-full.gguf")
    control_diff = {k: compare(base, control, k) for k in KEYS}
    # Fix tolerances against a complete F16 re-export, before opening the masked outputs.
    tol = {k: max(1e-5, 2 * v["max_abs"]) for k, v in control_diff.items()}
    result = {"precision": "F16", "runtime": "b13083", "image_id": row["id"],
              "image_sha256_after_padding": hashlib.sha256(image.read_bytes()).hexdigest(),
              "image_tokens": 225, "forced_cache_token_id": 42, "mask": mask,
              "control_full_export": control_diff, "atol": tol}
    for comp in ("vision", "decoder"):
        indices = ",".join(map(str, mask[comp]))
        setup = {"vskip" if comp == "vision" else "dskip": indices}
        reference = run(probe, args.work / f"{comp}-bypass", image, DECODER, VISION, **setup)
        compact = run(probe, args.work / f"{comp}-compact", image,
                      args.compact_decoder if comp == "decoder" else DECODER,
                      args.compact_vision if comp == "vision" else VISION)
        compared = {k: compare(reference, compact, k) for k in KEYS}
        result[comp] = compared
    result["passed"] = all(r["max_abs"] <= tol[k] and r.get("argmax_equal", True)
                           for c in ("vision", "decoder") for k, r in result[c].items())
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit("Numerical parity check failed")


if __name__ == "__main__":
    main()
