"""Run the 12k export checks and PTQ serially from selected PEFT factors and cloud hashes."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from mac_guard import snapshot

SOURCE = ROOT / ".local/kaggle-ocr-scale12k-v1/weights/export"


def guarded(folder, label, script, *args, stdout=None):
    mem = snapshot()
    if mem["swap_used_bytes"] or mem["swapout_pages"]:
        raise SystemExit(f"Swap preflight failed: {mem}")
    print(label, flush=True)
    subprocess.run([sys.executable, HERE.parent / "mac_guard.py", folder / f"{label}-guard.jsonl",
                    "python3", HERE / script, *args, "--scale12k"], check=True, stdout=stdout)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    args = cli.parse_args()
    work = args.work
    work.mkdir(parents=True, exist_ok=False)
    if not all((SOURCE / f"{c}-f16.gguf").is_file() for c in ("decoder", "vision")):
        guarded(work, "recovery", "recover_export.py", SOURCE / "decoder.head", SOURCE / "vision.head")
    guarded(work, "verify", "trained_export.py", "verify", work)
    with (work / "lora.json").open("x") as log:
        guarded(work, "lora", "verify_lora.py", stdout=log)
    guarded(work, "Q8_0", "trained_export.py", "Q8_0", work)
    subprocess.run(["python3", HERE / "trained_export.py", "audit", work, "--scale12k"], check=True)
    # Keep only the compressed array and compressed log in evidence.
    for path in sorted(work.glob("native-trained-f16.*")):
        if path.suffix in (".vision", ".prefill", ".cached_step", ".ids", ".log"):
            path.unlink()
    (work / "calibration.png").unlink()


if __name__ == "__main__":
    main()
