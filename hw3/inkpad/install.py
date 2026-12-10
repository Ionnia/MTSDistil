"""Use via hw2/mac_guard.py with an already booted, dedicated iPad Pro."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

from resources import BUNDLE, ROOT

sys.path.insert(0, str(ROOT / "hw3/ios"))
from trial import LOCAL, SIMCTL, prepare_weights, save, sha, sim, SOURCE, weights_for

APP = LOCAL / "air5/ink/LineReader.app"
TYPE = "com.apple.CoreSimulator.SimDeviceType.iPad-Pro-11-inch-3rd-generation"
NAME = "MTSDistil-Pro11-M1-Replay"
RUNTIME = "com.apple.CoreSimulator.SimRuntime.iOS-27-0"


def documents(device):
    return Path(sim("get_app_container", device, BUNDLE, "data")) / "Documents"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device")
    p.add_argument("out", type=Path)
    p.add_argument("--verify-example", action="store_true",
                   help="tap the example button, save its output, then stop the demo")
    p.add_argument("--update", action="store_true", help="update this demo in place, keeping its model files")
    args = p.parse_args()
    device = args.device
    devices = json.loads(sim("list", "devices", "-j"))["devices"][RUNTIME]
    entry = next(d for d in devices if d["udid"] == device)
    if (entry["state"] != "Booted" or entry["name"] != NAME or entry["deviceTypeIdentifier"] != TYPE
            or sim("getenv", device, "SIMULATOR_MODEL_IDENTIFIER") != "iPad13,5"):
        raise SystemExit("Expected the dedicated booted iPad Pro (11-inch, third generation)")
    out = args.out.resolve()
    out.mkdir(parents=True)
    expected = weights_for("ce-q8", json.loads(SOURCE.read_text()))
    registered = BUNDLE in sim("listapps", device)
    if registered:
        # Do not replace unrelated installations or re-copy weights on relaunch.
        tag = documents(device) / "inkpad-install.json"
        if not tag.exists() or json.loads(tag.read_text()) != expected:
            raise SystemExit("Unknown installation, refusing to overwrite it")
    if not registered or args.update:
        sim("install", device, APP)
    folder = documents(device)
    if not registered:
        save(folder / "inkpad-install.json", prepare_weights(folder, "ce-q8"))
    weights = {}
    for filename, dest in zip(expected, ("decoder.gguf", "vision.gguf"), strict=True):
        path = folder / dest
        weights[filename] = dict(sha256=sha(path), bytes=path.stat().st_size)
    binary = Path(sim("get_app_container", device, BUNDLE, "app")) / "LineReader"
    if weights != expected or sha(binary) != sha(APP / "LineReader"):
        raise SystemExit("Wrong installed model or binary")
    save(out / "environment.json", dict(bundle=BUNDLE, model="iPad13,5", device=TYPE, runtime=RUNTIME,
         chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
         binary_sha256=sha(binary), weights=weights, threads=8, budget=96, gpu=False, blas=False))

    def stop(_signal, _frame):
        raise SystemExit("Interrupted")

    signal.signal(signal.SIGTERM, stop)
    success = False
    proof = folder / "example-result.json"
    if args.verify_example and proof.is_file():
        proof.unlink()  # Generated only by this smoke test.
    try:
        extra = ["--verify-example"] if args.verify_example else []
        print(sim("launch", device, BUNDLE, *extra), flush=True)
        if args.verify_example:
            deadline = time.monotonic() + 70
            while not proof.exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("No example result")
                time.sleep(.1)
            result = json.loads(proof.read_text())
            print(result, flush=True)
            save(out / "result.json", result)
            if not (result["stop"] and result["text"] and result["strokes"] == 15
                    and result["prefix"] == 79 and result["image"] == 96):
                raise ValueError(result)
            time.sleep(.4)
            sim("io", device, "screenshot", out / "example.png")
        else:
            subprocess.run(["open", "-a", "/Applications/Xcode.app/Contents/Applications/DeviceHub.app",
                            f"devices://device/open?id={device}"], check=True)
            time.sleep(6)
            sim("io", device, "screenshot", out / "ready.png")
        success = True
    finally:
        if args.verify_example or not success:
            subprocess.run([*SIMCTL, "terminate", device, BUNDLE], check=False, timeout=10)


if __name__ == "__main__":
    main()
