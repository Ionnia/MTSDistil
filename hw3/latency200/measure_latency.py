"""Dev only. Each block starts a fresh, guarded llama-server with one warmup."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "geometry"))
import measure_dev as geometry

GRIDS = {
    96: [(12, 8), (16, 6), (24, 4), (32, 3), (48, 2)],
    72: [(9, 8), (12, 6), (18, 4), (24, 3), (36, 2)],
    # Follow-up. Retain the 128-token control's height except for very long lines.
    112: [(28, 4), (56, 2)],
}
ORDER = [("first", 96), ("first", 72), ("second", 72), ("second", 96)]
FOLLOWUP = [("first", 112), ("second", 112)]


def configure(budget):
    # Reuse geometry's exact canvas selection, worker and verifier with this dev design.
    geometry.ORDER = ORDER + FOLLOWUP
    geometry.GRIDS = GRIDS[budget]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--followup", action="store_true")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        block, budget = args.worker
        configure(int(budget))
        return geometry.worker(args.out, block, int(budget), False)

    args.out.mkdir(parents=True, exist_ok=False)
    runs = []
    for block, budget in (FOLLOWUP if args.followup else ORDER):
        print(block, budget, flush=True)
        with tempfile.TemporaryDirectory(dir=args.out) as scratch:
            folder = Path(scratch)
            memory = folder / "memory.jsonl"
            subprocess.run([sys.executable, geometry.ROOT / "hw2/mac_guard.py", memory,
                            sys.executable, __file__, folder, "--worker", block, str(budget)], check=True)
            runs.append(dict(geometry.read(folder / "result.json"), memory=geometry.lines(memory)))
        data = json.dumps(runs, ensure_ascii=False).encode()
        (args.out / "evidence.json.gz").write_bytes(gzip.compress(data, mtime=0))


if __name__ == "__main__":
    main()
