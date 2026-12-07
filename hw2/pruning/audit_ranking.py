"""Archive per-line scores or verify every pruning decision from the archived scores."""
import argparse
from collections import defaultdict
import gzip
import json
from math import isclose
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path(__file__).resolve().parent / "evidence"


def pack(work, archive):
    corpus = ROOT / ".local/hw-public/calib.jsonl"
    groups = {r["id"]: r["group"] for line in corpus.read_text().splitlines() if (r := json.loads(line))}
    with gzip.open(archive,"wt", encoding="utf-8") as stream:
        for p in sorted(work.glob("*-r*-*.tsv")):
            kind, round_no, branch = re.fullmatch(r"(vision|decoder)-r(\d+)-(base|skip\d+)",p.stem).groups()
            for line in p.read_text().splitlines():
                row_id,n,loss,*scores = line.split("\t")
                row = {"component":kind,"round":int(round_no),"branch":branch,"id":row_id,
                       "group":groups[row_id],"target_tokens":int(n),"ce":float(loss)}
                if scores:
                    row["cosine_distance"] = [float(x) for x in scores]
                stream.write(json.dumps(row, separators=(",",":"))+"\n")


def check(archive):
    runs = defaultdict(list)
    with gzip.open(archive,"rt") as stream:
        for line in stream:
            r=json.loads(line)
            runs[r["component"],r["round"],r["branch"]].append(r)
    def macro(rows, fn):
        scores=defaultdict(list)
        for row in rows:scores[row["group"]].append(fn(row))
        if set(scores) != {"text","formula","mixed"} or len(rows)!=len({r["id"] for r in rows}) or len(rows)!=18:
            raise ValueError("Incomplete or duplicated calibration group")
        return mean(mean(x) for x in scores.values())
    for kind,n in (("vision",32),("decoder",28)):
        report=json.loads((EVIDENCE/f"calibrated-{kind}.json").read_text())
        chosen=[]
        for i,claimed in enumerate(report["rounds"]):
            base=runs[kind,i,"base"]
            scores={j:macro(base,lambda r:r["cosine_distance"][j]) for j in range(n) if j not in chosen}
            shortlist=sorted(scores,key=lambda j:(scores[j],j))[:2]
            base_ce=macro(base,lambda r:r["ce"])
            delta={}
            for j in shortlist:
                rows=runs[kind,i,f"skip{j}"]
                if [(r["id"],r["target_tokens"]) for r in rows] != [(r["id"],r["target_tokens"]) for r in base]:
                    raise ValueError("Unpaired ablation")
                delta[j]=macro(rows,lambda r:r["ce"])-base_ce
                if not isclose(delta[j],claimed["single_skip_delta_ce"][str(j)],abs_tol=1e-9):
                    raise ValueError("Ablation CE mismatch")
            if min(shortlist,key=lambda j:(delta[j],j))!=claimed["chosen"]:
                raise ValueError("Chosen layer mismatch")
            chosen.append(claimed["chosen"])
        if sorted(chosen)!=report["removed"]:raise ValueError("Mask mismatch")
        print(kind, "Metal calibration", chosen)


def check_measured_masks():
    """Follow the primary HF shortlist through physical export to both benchmark manifests."""
    pruning = EVIDENCE.parent
    cloud = ROOT / "hw2/training/results/cloud-calibration"

    def load(path):
        return json.loads(path.read_text())

    masks = load(cloud / "mask.json")
    native = load(EVIDENCE / "native-parity-calibrated.json")
    if masks != load(pruning / "calibrated-mask.json") or masks != native["mask"]:
        raise ValueError("The HF and exported masks differ")
    ptq = load(EVIDENCE / "post-pruning-ptq.json")
    for kind, depth, config, part in (("vision", 32, "cal-v28", 1), ("decoder", 28, "cal-d26", 0)):
        ranking = load(cloud / f"{kind}-ranking.json")
        chosen = []
        for step in ranking["rounds"]:
            distances = {int(k): v for k, v in step["cosine"].items()}
            if distances.keys() != set(range(depth)) - set(chosen):
                raise ValueError(f"Unexpected block indices in {kind}")
            shortlist = sorted(distances, key=lambda k: (distances[k], k))[:2]
            deltas = {int(k): v for k, v in step["single_skip_delta_ce"].items()}
            if set(shortlist) != deltas.keys() or min(shortlist, key=lambda k: (deltas[k], k)) != step["chosen"]:
                raise ValueError(f"HF shortlist or CE decision differs in {kind}")
            chosen.append(step["chosen"])
        if sorted(chosen) != masks[kind] or ranking["removed"] != masks[kind]:
            raise ValueError(f"Wrong HF mask in {kind}")
        kept = [i for i in range(depth) if i not in chosen]
        parity = load(cloud / f"{kind}-parity.json")
        if not parity["passed"] or not parity["next_token_equal"] or parity["kept_old_indices"][kind] != kept:
            raise ValueError(f"HF parity failure in {kind}")
        for name in ("vision", "prefill", "cached_step"):
            vector = native[kind][name]
            if (parity["max_abs"][name] > parity["tolerance"][name]
                    or vector["max_abs"] > native["atol"][name]
                    or (name != "vision" and not vector["argmax_equal"])):
                raise ValueError(f"Bypass and physical export differ in {kind} {name}")
        for dtype in ("f16", "q8"):
            info = load(EVIDENCE / f"{config}-{dtype}.json")
            if (info["removed"] != masks[kind] or info["kept_old_indices_in_new_order"] != kept
                    or info["output_depth"] != len(kept) or info["input_depth"] != depth
                    or info["verified_tensor_payloads"] != info["output_tensors"]
                    or info["output_tensors"] != ptq[kind]["verified_tensor_payloads"]):
                raise ValueError(f"Wrong export in {config}-{dtype}")
        # The two possible PTQ orders have identical tensor payloads but different containers.
        q8 = load(EVIDENCE / f"{config}-q8.json")
        if q8["output_sha256"] != ptq[kind]["q8_then_prune_sha256"]:
            raise ValueError(f"Unexpected PTQ artifact for {config}")
        for split in ("dev", "private"):
            manifest = load(pruning / f"calibrated-{split}/manifest.json")
            suffix = manifest["pairs"][config][part]
            prefix = "mmproj-" if part else ""
            model = manifest["models"][f"{prefix}Qwen2-VL-2B-Instruct-{suffix}.gguf"]
            if model != {"bytes": q8["output_bytes"], "sha256": q8["output_sha256"]}:
                raise ValueError(f"Wrong benchmark model in {config} {split}")
        print(kind, "HF calibration", chosen, "measured on dev and private", q8["output_sha256"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack-from", type=Path)
    args=cli.parse_args()
    archive=EVIDENCE/"calibration-rows.jsonl.gz"
    if args.pack_from:pack(args.pack_from,archive)
    check(archive)
    check_measured_masks()
