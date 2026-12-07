"""Compare matched HF and llama.cpp F16 fingerprints, including the tokenized prompt."""

import argparse
import json
from pathlib import Path
import numpy as np

KEYS = ("vision", "prefill", "cached_step")


def native_arrays(prefix):
    if prefix.suffix == ".npz":
        with np.load(prefix, allow_pickle=False) as data:
            return {k: data[k] for k in (*KEYS, "input_ids")}
    return {
        "input_ids": np.loadtxt(prefix.with_suffix(".ids"), dtype=np.int64, ndmin=1),
        **{k: np.fromfile(prefix.with_suffix("." + k), dtype="<f4") for k in KEYS},
    }


def compare(hf_path, prefix):
    native = native_arrays(prefix)
    with np.load(hf_path, allow_pickle=False) as hf:
        ids = native["input_ids"]
        if ids.shape != (238,) or not np.array_equal(ids, hf["input_ids"].reshape(-1)):
            raise ValueError("HF and GGUF prompts have different token IDs")
        grid = hf["image_grid_thw" if "image_grid_thw" in hf else "grid_thw"].reshape(-1).tolist()
        if hf["forced_token"].reshape(-1).tolist() != [42]:
            raise ValueError("Cached step must use token 42")
        if grid != [1, 10, 90] or np.count_nonzero(ids == 151655) != 225:
            raise ValueError(f"Image grid or number of visual tokens differs: {grid}")
        out = {}
        for k in KEYS:
            a = hf[k].reshape(-1).astype(np.float64)
            b = native[k].reshape(-1).astype(np.float64)
            expected = 225 * 1536 if k == "vision" else 151936
            if len(a) != expected or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(k)
            diff = a - b
            out[k] = {
                "n": len(a),
                "max_abs": float(np.max(np.abs(diff))),
                "rmse": float(np.sqrt(np.mean(diff**2))),
                "cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
            }
            if k != "vision":
                out[k].update(hf_top1=int(a.argmax()), native_top1=int(b.argmax()))
    return {"prompt_ids": len(ids), "image_grid_thw": grid, "vectors": out}


def evaluate(base_hf, base_native, candidate_hf=None, candidate_native=None):
    control = compare(base_hf, base_native)
    # Register tolerances against full-model cross-runtime discrepancies first.
    limits = {
        k: {m: max(1e-5, 2 * control["vectors"][k][m]) for m in ("max_abs", "rmse")} for k in KEYS
    }
    report = {"full_model_control": control, "candidate_limits": limits}
    if candidate_hf:
        with np.load(base_hf) as base, np.load(candidate_hf) as trained:
            if not np.array_equal(base["input_ids"], trained["input_ids"]):
                raise ValueError("Control and candidate prompts differ")
        candidate = compare(candidate_hf, candidate_native)
        good = all(
            candidate["vectors"][k][m] <= limit for k in KEYS for m, limit in limits[k].items()
        )
        tops = all(
            candidate["vectors"][k]["hf_top1"] == candidate["vectors"][k]["native_top1"]
            for k in KEYS[1:]
        )
        report.update(candidate=candidate, within_control_limits=good, top1_agrees=tops)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_hf", type=Path)
    parser.add_argument("base_native", type=Path, help="Prefix from parity_probe.cpp or compressed native NPZ")
    parser.add_argument("--candidate-hf", type=Path)
    parser.add_argument("--candidate-native", type=Path)
    a = parser.parse_args()
    if bool(a.candidate_hf) != bool(a.candidate_native):
        parser.error("Supply both candidate files")
    report = evaluate(a.base_hf, a.base_native, a.candidate_hf, a.candidate_native)
    print(json.dumps(report, indent=2))
    if a.candidate_hf and not (report["within_control_limits"] and report["top1_agrees"]):
        raise SystemExit("Trained export exceeds the control limits or changes a top-1 token")


if __name__ == "__main__":
    main()
