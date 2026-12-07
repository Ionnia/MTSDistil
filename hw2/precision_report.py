"""Validate each logged block and rebuild the component-ablation metrics and decisions."""
import argparse
import gzip
import json
import sys
from pathlib import Path

from analyze import read_block, time_metrics
from benchmark import write_json
from precision_matrix import BASE, ROOT

sys.path.insert(0, str(ROOT / "hw3"))
from replay import evaluate, markdown, normalize


def report(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    private = not (manifest["public_dev_sha256"] or manifest.get("public_test_sha256"))
    base = json.loads((BASE / "manifest.json").read_text())
    observed = list(dict.fromkeys(c for b in manifest["blocks"].values() for c in b["configs"]))
    if private:
        pages = {key: Path(key).stem.rsplit("-", 1)[0] for key in manifest["samples"]}
    else:
        pages = json.loads((folder / "page_index.json").read_text())
        if set(pages) != set(manifest["samples"]):
            raise ValueError("Incomplete public page index")
    out, formatted = {}, []
    for config in observed:
        rows, memory, repeats = [], [], []
        for block in ("first", "second", "repeat"):
            if block not in manifest["blocks"]:
                continue
            design = manifest["blocks"][block]
            reused = private and config in ("fp16", "q8") and config not in design["configs"]
            if reused:
                target = BASE / block
                if design["images"] != base["blocks"][block]["images"]:
                    raise ValueError("Reused hardware baseline has a different sample order")
            elif config in design["configs"]:
                target = folder / block / config
            else:
                continue
            batch = read_block(target, config, design["images"])
            meta = json.loads((target / f"{config}.json").read_text())
            if meta["requests"] != len(batch) or meta["image_tokens"] != 225:
                raise ValueError("Block metadata mismatch")
            for r in batch:
                sample = manifest["samples"][r["image"]]
                if r["reference"] != sample["reference"] or r["group"] != sample["group"]:
                    raise ValueError(f"Reference drift: {r['image']}")
            if block == "repeat":
                repeats = batch
            else:
                rows.extend(batch)
                memory.append(meta["server_peak_rss_bytes"])
        by_image = {r["image"]: r for r in rows}
        if len(by_image) != len(rows) or set(by_image) != set(manifest["samples"]):
            raise ValueError("Missing or duplicated row")
        for row in rows:
            formatted.append({"config": config, "image": row["image"],
                              "markdown": markdown(normalize(row["prediction"]))})
        q = {}
        for stage, apply in [("raw", False), ("markdown", True)]:
            groups = evaluate(rows, apply)["groups"]
            q[stage] = {g: {**counts, "cer": counts["edits"] / counts["chars"]}
                        for g, counts in groups.items() if counts["chars"]}
        page_quality = {}
        for page in sorted(set(pages.values())):
            subset = [r for r in rows if pages[r["image"]] == page]
            page_quality[page] = {g: {**v, "cer": v["edits"] / v["chars"]}
                                  for g, v in evaluate(subset, True)["groups"].items() if v["chars"]}
        out[config] = {"page_quality": page_quality, "weights_bytes": meta["weights_bytes"], "peak_rss_bytes": max(memory),
                       "quality": q, "times": time_metrics(rows)}
        if repeats:
            same = [by_image[r["image"]] for r in repeats]
            out[config]["control"] = {
                "n": len(repeats), "identical_predictions": sum(
                    x["prediction"] == y["prediction"] for x, y in zip(same, repeats, strict=True)),
                "primary": time_metrics(same), "repeat": time_metrics(repeats)}
    decision = {}
    if manifest["public_dev_sha256"] and "q8" in out:
        baseline = out["q8"]
        for candidate in ("q4-q8", "q5-q8"):
            if candidate not in out:
                continue
            reduced = out[candidate]
            qa, qb = reduced["quality"]["markdown"], baseline["quality"]["markdown"]
            saving = 1 - reduced["weights_bytes"] / baseline["weights_bytes"]
            text = qa["text"]["cer"] - qb["text"]["cer"]
            mixed = qa["mixed"]["cer"] - qb["mixed"]["cer"]
            formula = qa["formula"]["exact"] - qb["formula"]["exact"]
            decision[candidate] = {"vs": "q8", "weight_saving": saving, "text_cer_delta": text,
                                   "mixed_cer_delta": mixed, "formula_exact_count_delta": formula,
                                   "passes_quality": text <= 0.01 and mixed <= 0.01 and formula >= 0,
                                   "passes_size": saving >= 0.20}
    return {"measurements": out, "dev_decisions": decision}, formatted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true", help="Compare saved metrics and Markdown outputs")
    args = parser.parse_args()
    result, formatted = report(args.folder)
    summary = args.folder / "summary.json"
    rows = args.folder / "formatted.jsonl.gz"
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in formatted).encode()
    if args.check:
        if json.loads(summary.read_text()) != result or gzip.decompress(rows.read_bytes()) != data:
            raise SystemExit("Stored metrics or formatted predictions differ")
    else:
        write_json(summary, result)
        rows.write_bytes(gzip.compress(data, mtime=0))
