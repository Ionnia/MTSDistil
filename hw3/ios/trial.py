"""Launch a guarded in-process OCR experiment on a dedicated Air 5 Simulator."""
import argparse
import base64
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import io
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from PIL import Image
from profiles import SCALE, SOURCE, weights_for

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hw2"), str(ROOT / "hw1/experiments")]
from mac_guard import snapshot, GIB
from run import image_url, LARGE, SMALL, SYSTEM

LOCAL = ROOT / ".local"
APP = LOCAL / "air5/LineReader.app"
BUNDLE = "edu.hse.mtsdistil.LineReader"
PUBLIC = LOCAL / "hw-public-expanded"
SIMCTL = ["xcrun", "simctl"]


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sim(*args):
    return subprocess.check_output([*SIMCTL, *args], text=True, timeout=150).strip()


def installed(device):
    if BUNDLE not in sim("listapps", device):
        return False
    # A shutdown can leave a stale Launch Services entry pointing to two
    # deleted containers. Refuse to replace any existing bundle or app data.
    for kind in ("app", "data"):
        container = Path(sim("get_app_container", device, BUNDLE, kind))
        try:
            container.stat()
        except FileNotFoundError:
            continue
        return True
    return False


def uninstall(device):
    sim("uninstall", device, BUNDLE)
    # Give the simulator time to persist the uninstall before shutdown.
    for _ in range(12):
        time.sleep(1)
        if BUNDLE not in sim("listapps", device):
            time.sleep(3)
            return
    raise RuntimeError("LineReader is still registered after uninstall")


def prepare_weights(folder, model):
    manifest = json.loads(SOURCE.read_text())
    assert manifest["prompt"] == SYSTEM
    pair = weights_for(model, manifest)
    weights = {}
    for filename, dest in zip(pair, ("decoder", "vision"), strict=True):
        dst = folder / (dest + ".gguf")
        subprocess.run(["cp", "-c", (LOCAL / "hw2-models" / filename).resolve(), dst], check=True)
        weights[filename] = {"bytes": dst.stat().st_size, "sha256": sha(dst)}
        if weights[filename] != pair[filename]:
            raise ValueError(filename)

    return weights


def prepare(folder, model, budget, cache, gpu, per_group):
    manifest = json.loads(SOURCE.read_text())
    weights = prepare_weights(folder, model)

    def rows(split):
        return [json.loads(line) for line in (PUBLIC / (split + ".jsonl")).read_text().splitlines()]

    test = {row["id"]: row for row in rows("test")}
    # Single cold request on dev with a real answer. Drop its entire KV before test.
    selected = [next(row for row in rows("dev") if row["group"] == "text")]
    for block in ("first", "second"):
        used = {"text": 0, "formula": 0}
        for image in manifest["blocks"][block]["images"]:
            row = test[image]
            if used[row["group"]] < per_group:
                selected.append(row)
                used[row["group"]] += 1
    url_hashes = {}
    for row in selected:
        path = PUBLIC / row["image"]
        assert sha(path) == row["sha256"] and Image.open(path).mode == "RGB"
        dest = folder / (row["id"] + ".png")
        dest.write_bytes(path.read_bytes())
        padded = image_url(path, LARGE if budget == 225 else SMALL)
        if row["split"] == "test":
            url_hashes[row["id"]] = hashlib.sha256(padded.encode()).hexdigest()
        rgb = Image.open(io.BytesIO(base64.b64decode(padded.split(",")[1]))).tobytes()
        row["padded_rgb_sha256"] = hashlib.sha256(rgb).hexdigest()
    config = {"profile": model, "budget": budget, "cache": cache, "gpu": gpu, "system": SYSTEM,
              "images": [row["id"] for row in selected]}
    save(folder / "run.json", config)
    return {**config, "weights": weights, "samples": selected, "test_data_url_sha256": url_hashes}


def wait_ready(check):
    # Boot can temporarily inflate the simulator's file cache and compiler footprint.
    deadline = time.monotonic() + 90
    while snapshot()["headroom_est_bytes"] < 10*GIB and time.monotonic() < deadline:
        time.sleep(1)
    check(10)


def trial(device, out, model, budget, cache, gpu, count, check):
    out.mkdir()
    folder = Path(sim("get_app_container", device, BUNDLE, "data")) / "Documents"
    meta = prepare(folder, model, budget, cache, gpu, count)
    save(out / "manifest.json", meta)
    wait_ready(check)
    print("Launching", model, budget, "cache", cache, "GPU requested", gpu, flush=True)
    with (out / "app.log").open("wb") as log, (out / "rows.jsonl").open("w") as output:
        proc = subprocess.Popen([*SIMCTL, "launch", "--console", device, BUNDLE],
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            for i, image in enumerate(meta["images"]):
                end = time.monotonic() + 160
                path = folder / f"{i}.json"
                while not path.exists():
                    if time.monotonic() > end or proc.poll() is not None:
                        raise RuntimeError(f"Simulator stopped or timed out. See {out}/app.log")
                    time.sleep(0.15)
                row = json.loads(path.read_text())
                assert (row["image"], row["profile"]) == (image, model)
                print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                print(i, image, "%.3f %.3f" % (row["first_s"], row["final_s"]),
                      row["peak_bytes"], row["prediction"][:70], flush=True)
            time.sleep(0.25)
            sim("io", device, "screenshot", out / "screen.png")
        finally:
            if proc.poll() is None:
                subprocess.run([*SIMCTL, "terminate", device, BUNDLE], timeout=10, check=False)
                proc.wait(timeout=15)
    publish_log(out / "app.log", out / "app.log.gz")


def publish_log(source, dest):
    # Keep the complete inference log, excluding local user and ephemeral container names.
    log = source.read_text()
    with gzip.open(dest, "wt") as target:
        target.write(re.sub(r"/Users/[^/]+/Library/Developer/CoreSimulator/Devices/.+?/Documents/",
                            "<APP>/Documents/", log))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", help="shutdown MTSDistil-Air5 simulator UDID")
    parser.add_argument("out", type=Path)
    parser.add_argument("--budget", type=int, choices=(225, 128), default=225)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--per-group", type=int, choices=range(13), default=12,
                        help="rows per group per block, 0 runs just one cold input")
    parser.add_argument("--profiles", nargs="+", default=["fp16", "ce-q8"], choices=["fp16", "ce-q8", SCALE])
    args = parser.parse_args()
    if SCALE in args.profiles and (args.profiles != [SCALE] or not args.cpu or not args.cache
                                  or args.budget != 225 or args.per_group != 12):
        parser.error("Run scale-q8 separately with --cpu --cache at 225 tokens on all 48 rows")
    out = args.out.resolve()
    device = args.device
    runtime = "com.apple.CoreSimulator.SimRuntime.iOS-27-0"
    devices = json.loads(sim("list", "devices", "-j"))["devices"][runtime]
    air = next(d for d in devices if d["udid"] == device)
    if (air["state"] != "Shutdown" or air["name"] not in {"MTSDistil-Air5", "MTSDistil-Air5-scale12k"} or
            not air["deviceTypeIdentifier"].endswith(".iPad-Air-5th-generation")):
        raise SystemExit("Use a dedicated shutdown MTSDistil-Air5 simulator")
    out.mkdir(parents=True)
    save(out / "environment.json", {"runtime": runtime, "type": air["deviceTypeIdentifier"],
         "xcode": subprocess.check_output(["xcodebuild", "-version"], text=True).strip(),
         "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
         "binary_sha256": sha(APP / "LineReader"), "release": "b13083", "context": 2048,
         "limit": 128, "sampling": "greedy", "threads": 8 if args.cpu else 4})
    with guarded_boot(device, out) as check:
        for model in args.profiles:
            if installed(device):
                raise RuntimeError("Refusing to overwrite an existing LineReader installation")
            wait_ready(check)
            sim("install", device, APP)
            try:
                trial(device, out / model, model,
                      args.budget if model != "fp16" else 225,
                      args.cache and model != "fp16", not args.cpu, args.per_group, check)
            finally:
                uninstall(device)


@contextmanager
def guarded_boot(device, out):
    # Simulator apps run outside the launcher's process group. On pressure, explicitly
    # terminate our bundle and shut down only our dedicated simulator in finally.
    stop = threading.Event()

    def interrupt(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)

    with (LOCAL / "mac-model.lock").open("a") as lock, (out / "memory.jsonl").open("w") as log:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

        def check(gib):
            mem = snapshot()
            print(json.dumps(dict(time=time.time(), **mem)), file=log, flush=True)
            if (mem["headroom_est_bytes"] < gib*GIB or mem["pressure_level"] != 1 or
                    mem["swap_used_bytes"] or mem["swapout_pages"]):
                raise RuntimeError(f"Memory gate failed: {mem}")

        def guard():
            try:
                while not stop.wait(.35):
                    check(5)
            except Exception as exc:
                print(exc, file=sys.stderr)
                os.kill(os.getpid(), signal.SIGTERM)

        check(10)
        monitor = threading.Thread(target=guard, daemon=True)
        monitor.start()
        try:
            sim("boot", device)
            sim("bootstatus", device)
            yield check
        finally:
            stop.set()
            monitor.join()
            subprocess.run([*SIMCTL, "shutdown", device], timeout=45, check=False)
            check(5)


if __name__ == "__main__":
    main()
