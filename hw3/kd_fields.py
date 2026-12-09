"""Decompose the normalized merger loss on the 18 frozen calibration examples only."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EVIDENCE = ROOT / "hw2/pruning/evidence"
CALIB = ROOT / "hw2/training/results/calib.jsonl"
PUBLIC = ROOT / ".local/hw-public-expanded"
PROBE = ROOT / ".local/pruning/probe"
sys.path[:0] = [str(ROOT / "hw2"), str(ROOT / "hw2/pruning")]


def require(ok, item):
    if not ok:
        raise ValueError(item)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def calibration():
    ref = json.loads((EVIDENCE / "calibrated-vision.json").read_text())
    require(digest(CALIB) == ref["calib_manifest_sha256"], CALIB)
    rows = [json.loads(line) for line in CALIB.read_text().splitlines()]
    require(Counter(r["group"] for r in rows) == {"text": 6, "mixed": 6, "formula": 6}
            and all(r["split"] == "calib" for r in rows), CALIB)
    return rows


def mask(size):
    w, h = size
    width, height = (1260, round(h/w*1260)) if w > 9*h else (round(w/h*140), 140)
    left, top = round((1260-width)/2), round((140-height)/2)
    return [x+28 <= left or left+width <= x or y+28 <= top or top+height <= y
            for y in range(0, 140, 28) for x in range(0, 1260, 28)]


def prepare(row):
    import numpy as np
    from PIL import Image, ImageOps

    path = PUBLIC / row["image"]
    require(digest(path) == row["sha256"], path)
    with Image.open(path) as src:
        image = ImageOps.pad(src.convert("RGB"), (1260, 140), method=Image.Resampling.LANCZOS, color="white")
        area = ImageOps.pad(Image.new("L", src.size, 255), image.size, color=0)
        # The processor enumerates block rows then block columns, each containing 2x2 patches.
        active = np.asarray(area).reshape(10, 14, 90, 14).any((1, 3))
        order = active.reshape(5, 2, 45, 2).transpose(0, 2, 1, 3).reshape(225, 4)
        require((~order.any(1)).tolist() == mask(src.size), row["id"])
        return list(src.size), image, hashlib.sha256(image.tobytes()).hexdigest()


def capture(folder):
    import numpy as np
    import torch
    from torch.nn.functional import normalize
    import PIL
    from native_parity import DECODER, VISION, FLOAT, run
    from mac_guard import snapshot

    require(snapshot()["swapout_pages"] == 0, "preflight")
    torch.set_num_threads(1)
    weights = [DECODER, VISION, FLOAT / "vision-cal-v28.gguf"]
    info = json.loads((EVIDENCE / "cal-v28-f16.json").read_text())
    hashes = [digest(path) for path in weights]
    require(hashes == [json.loads((EVIDENCE / "float-d28.json").read_text())["input_sha256"],
                       info["input_sha256"], info["output_sha256"]] and info["removed"] == [15, 22, 24, 25],
            "original decoder, ViT32 and bare ViT28")
    rows = []
    control = json.loads((ROOT / "hw2/training/results/fingerprint/hf-base.json").read_text())
    with TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        for row in calibration():
            size, image, pixels = prepare(row)
            png = work / "input.png"
            image.save(png)
            vectors, logs = [], []
            for depth, vision in zip((32, 28), weights[1:]):
                prefix = run(PROBE, work/str(depth), png, DECODER, vision)
                log = prefix.with_suffix(".log").read_text()
                keep = [line for line in log.splitlines() if re.search(
                    r"load_hparams: (n_layer|patch_size|n_merge|n_wa_pattern|projector):|"
                    r"mtmd_backends: using|image_tokens->n[xy]|output embedding shape|"
                    r"copying image 1/1|^decoding image batch|picking default device:", line)]
                logs.append(keep)
                a = np.fromfile(prefix.with_suffix(".vision"), dtype="<f4").reshape(225, 1536)
                require(np.isfinite(a).all() and (np.linalg.norm(a, axis=1) > 1e-12).all(), row["id"])
                vectors.append(torch.from_numpy(a))
            teacher, student = vectors
            if row["sha256"] == control["source_sha256"]:
                with np.load(EVIDENCE / "native-full-f16.npz") as original:
                    require(pixels == control["padded_pixels_sha256"] and
                            np.array_equal(teacher.numpy().ravel(), original["vision"]), "control fingerprint")
            # The teacher cache in experiment.py is stored as FP16, then promoted to FP32.
            target = teacher.half().float()
            kd = (normalize(student.float(), dim=-1) - normalize(target, dim=-1)).square().sum(-1)
            check = 2 - 2*torch.cosine_similarity(student.double(), target.double(), dim=-1)
            error = (kd.double() - check).abs().max().item()
            require(error < 1e-5, "cosine identity")
            rows.append(dict(id=row["id"], size=size, rgb_sha256=pixels, logs=logs,
                             features_sha256=[hashlib.sha256(v.numpy().tobytes()).hexdigest() for v in vectors],
                             max_cosine_error=error, kd=kd.tolist()))
            print(len(rows), row["id"], flush=True)
    data = dict(models=hashes, probe=digest(PROBE), source=digest(ROOT / "hw2/pruning/parity_probe.cpp"),
                mtmd=digest(ROOT / ".local/llama-b13083/libmtmd.dylib"),
                pillow=PIL.__version__, numpy=np.__version__, torch=torch.__version__, rows=rows)
    (folder / "positions.json.gz").write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))


def check_order(rows):
    """Compare the aligned positions to a deliberately transposed control on the shared formula."""
    import numpy as np

    hf = ROOT / "hw2/training/results/fingerprint"
    info = json.loads((hf / "hf-base.json").read_text())
    control = next(r for r in rows if r["id"] == Path(info["source_png"]).stem)
    with np.load(hf / "hf-base.npz") as t4, np.load(EVIDENCE / "native-full-f16.npz") as metal:
        require(t4["grid_thw"].tolist() == [1, 10, 90] and
                control["rgb_sha256"] == info["padded_pixels_sha256"] and
                control["features_sha256"][0] == hashlib.sha256(metal["vision"].tobytes()).hexdigest(),
                "control formula")
        a, b = [src["vision"].astype(np.float64).reshape(225, 1536) for src in (t4, metal)]
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    swapped = b.reshape(5, 45, 1536).transpose(1, 0, 2).reshape(225, 1536)
    aligned, wrong = (float(np.sum(a*v, axis=1).mean()) for v in (b, swapped))
    require(aligned > wrong, "merger order")
    print("Mean per-position cosine against HF, aligned / transposed:", aligned, wrong)


def summarize(folder, images):
    mem = [json.loads(line) for line in (folder / "memory.jsonl").read_text().splitlines()]
    require(len(mem) > 1 and mem[0]["headroom_est_bytes"] >= 10 << 30 and
            all(m["pressure_level"] == 1 and m["headroom_est_bytes"] >= 5 << 30 and
                m["swap_used_bytes"] == m["swapout_pages"] == 0 for m in mem), "memory")
    with gzip.open(folder / "positions.json.gz", "rt") as stream:
        data = json.load(stream)
    info = json.loads((EVIDENCE / "cal-v28-f16.json").read_text())
    require(data["models"] == [json.loads((EVIDENCE / "float-d28.json").read_text())["input_sha256"],
                               info["input_sha256"], info["output_sha256"]] and
            data["source"] == digest(ROOT / "hw2/pruning/parity_probe.cpp"), "provenance")
    if images:
        check_order(data["rows"])
    formula_shares = {}
    groups = {g: ([], []) for g in ("text", "formula", "mixed", "all")}
    for sample, r in zip(calibration(), data["rows"], strict=True):
        require(sample["id"] == r["id"] and len(r["kd"]) == 225 and r["max_cosine_error"] < 1e-5
                and all(0 <= k <= 4.00001 for k in r["kd"]), sample["id"])
        for depth, log in zip((32, 28), r["logs"], strict=True):
            text = " ".join(" ".join(log).split())
            require(all(s in text for s in [f"n_layer: {depth}", "patch_size: 14", "n_merge: 2",
                    "n_wa_pattern: 0", "projector: qwen2vl_merger", "using MTL0 backend", "Apple M4 Pro",
                    "image_tokens->nx = 45", "image_tokens->ny = 5", "(nx=1260, ny=140)",
                    "output embedding shape [1536, 225, 1]", "n_tokens_batch = 225"]), r["id"])
        if images:
            size, _, sha = prepare(sample)
            require((size, sha) == (r["size"], r["rgb_sha256"]), r["id"])
        flags = mask(r["size"])
        if sample["group"] == "formula":
            background = math.fsum(v for blank, v in zip(flags, r["kd"], strict=True) if blank)
            formula_shares[r["id"]] = dict(position_share=sum(flags)/225, loss_share=background/math.fsum(r["kd"]))
        for blank, loss in zip(flags, r["kd"], strict=True):
            for g in (sample["group"], "all"):
                groups[g][int(blank)].append(loss)
    result = dict(min_headroom_bytes=min(m["headroom_est_bytes"] for m in mem),
                  max_cosine_error=max(r["max_cosine_error"] for r in data["rows"]))
    for g, (overlap, fields) in groups.items():
        total = len(overlap)+len(fields)
        value = math.fsum(overlap+fields)
        result[g] = dict(n=total, outside=len(fields), position_share=len(fields)/total,
                         loss_share=math.fsum(fields)/value, kd=value/total, weighted_kd=0.1*value/total,
                         mean_outside=math.fsum(fields)/len(fields) if fields else None,
                         mean_overlap=math.fsum(overlap)/len(overlap))
    result["formula_rows"] = formula_shares
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=HERE / "kd_fields")
    cli.add_argument("--run", action="store_true")
    cli.add_argument("--images", action="store_true")
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        capture(args.folder)
    else:
        out = args.folder / "summary.json"
        if args.run:
            args.folder.mkdir(parents=True, exist_ok=False)
            subprocess.run([sys.executable, ROOT / "hw2/mac_guard.py", args.folder / "memory.jsonl",
                            sys.executable, __file__, args.folder, "--worker"], check=True)
        summary = summarize(args.folder, args.images)
        if args.run:
            out.write_text(json.dumps(summary, indent=2) + "\n")
        else:
            require(json.loads(out.read_text()) == summary, out)
        print(json.dumps(summary, indent=2))
