"""Run paired, wall-clock stroke replay in a dedicated iPad Pro Simulator."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ios"))
from trial import (BUNDLE, LOCAL, PUBLIC, SIMCTL, SYSTEM, guarded_boot, installed,
                   prepare_weights, publish_log, save, sha, sim, uninstall, wait_ready)

APP = LOCAL / "air5/replay/LineReader.app"
DEVICE_TYPE = "com.apple.CoreSimulator.SimDeviceType.iPad-Pro-11-inch-3rd-generation"
RUNTIME = "com.apple.CoreSimulator.SimRuntime.iOS-27-0"
NAME = "MTSDistil-Pro11-M1-Replay"
DEMO = "mw-002ae6d5dd4173e4"


def prepare(folder, manifest):
    weights = prepare_weights(folder, "ce-q8")
    dev = json.loads((PUBLIC / "dev.jsonl").read_text().splitlines()[0])
    source = PUBLIC / dev["image"]
    if dev["id"] != "ru-2707-1" or sha(source) != dev["sha256"]:
        raise ValueError("cold example mismatch")
    (folder / "cold.png").write_bytes(source.read_bytes())
    lines = [dict(id=dev["id"], arm="cold", frames=[dict(path="cold.png", at_ms=0)])]
    for i, sample in enumerate(json.loads(manifest.read_text())["samples"]):
        frames = []
        for k, frame in enumerate(sample["frames"], 1):
            if frame["stroke"] != k or frame["final"] != (k == len(sample["frames"])):
                raise ValueError("bad event order")
            path = manifest.parent / frame["path"]
            if sha(path) != frame["sha256"]:
                raise ValueError(path)
            # Opaque local filename. No labels, hashes or geometry in run.json.
            filename = f"{i}-{k}.png"
            (folder / filename).write_bytes(path.read_bytes())
            frames.append(dict(path=filename, at_ms=frame["at_ms"]))
        for arm in (("after", "live") if i % 2 == 0 else ("live", "after")):
            lines.append(dict(id=sample["id"], arm=arm, frames=frames))
    save(folder / "run.json", dict(system=SYSTEM, lines=lines))
    return weights, lines


def measure(device, folder, out, lines, demo=False):
    with (out / "app.log").open("wb") as log, (out / "rows.jsonl").open("x") as rows:
        proc = subprocess.Popen([*SIMCTL, "launch", "--console", device, BUNDLE],
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            for i, request in enumerate(lines):
                path = folder / f"{i}.json"
                deadline = time.monotonic() + 120
                while not path.exists():
                    if time.monotonic() > deadline or proc.poll() is not None:
                        raise RuntimeError(f"Simulator stopped or timed out. See {out}/app.log")
                    time.sleep(.15)
                row = json.loads(path.read_text())
                if (row["id"], row["arm"]) != (request["id"], request["arm"]) or not row["active"]:
                    raise ValueError("wrong line or inactive app")
                print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=rows, flush=True)
                t = row["frames"][-1]["arrive_ms"]
                last = [event for event in row["ui"] if event["rev"] == len(row["frames"])]
                print(i, row["id"], row["arm"], len(row["jobs"]),
                      "%.1f %.1f" % (last[0]["at_ms"]-t, last[-1]["at_ms"]-t),
                      row["jobs"][-1]["markdown"][:80], flush=True)
                if demo and i == 0:
                    # Separate illustration only. Strokes 11 and 12 arrive
                    # at +4256 and +7218 ms. Take a snapshot during the pause.
                    time.sleep(6.3)
                    sim("io", device, "screenshot", out / "draft.png")
            time.sleep(.25)
            sim("io", device, "screenshot", out / "screen.png")
        finally:
            if proc.poll() is None:
                subprocess.run([*SIMCTL, "terminate", device, BUNDLE], timeout=10, check=False)
                proc.wait(timeout=15)
    publish_log(out / "app.log", out / "app.log.gz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", help=f"shutdown {NAME} UDID")
    parser.add_argument("inputs", choices=("fixtures", "words"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--demo", action="store_true", help="separate one-line UI illustration")
    args = parser.parse_args()
    if args.demo and args.inputs != "fixtures":
        parser.error("the demonstration uses a MathWriting recording")
    device = args.device
    devices = json.loads(sim("list", "devices", "-j"))["devices"][RUNTIME]
    profile = next(d for d in devices if d["udid"] == device)
    if (profile["state"] != "Shutdown" or profile["name"] != NAME
            or profile["deviceTypeIdentifier"] != DEVICE_TYPE or not profile["isAvailable"]):
        raise SystemExit(f"Use a dedicated shutdown {NAME} simulator")
    manifest = HERE / args.inputs / "manifest.json"
    out = args.out.resolve()
    out.mkdir(parents=True)
    with guarded_boot(device, out) as check:
        if installed(device):
            raise RuntimeError("Refusing to overwrite an existing LineReader installation")
        wait_ready(check)
        sim("install", device, APP)
        try:
            folder = Path(sim("get_app_container", device, BUNDLE, "data")) / "Documents"
            weights, lines = prepare(folder, manifest)
            if args.demo:
                lines = [lines[0], next(r for r in lines if r["id"] == DEMO and r["arm"] == "live")]
                save(folder / "run.json", dict(system=SYSTEM, lines=lines))
                time.sleep(30)  # allow startup activity to settle before capturing the screen
            save(out / "environment.json", dict(
                runtime=RUNTIME, type=DEVICE_TYPE, name=NAME, release="b13083", context=2048,
                xcode=subprocess.check_output(["xcodebuild", "-version"], text=True).strip(),
                chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                binary_sha256=sha(APP / "LineReader"), manifest_sha256=sha(manifest),
                weights=weights, budget=96, cache=True, gpu=False, blas=False,
                limit=128, sampling="greedy", threads=8, system=SYSTEM))
            wait_ready(check)
            measure(device, folder, out, lines, args.demo)
        finally:
            uninstall(device)


if __name__ == "__main__":
    main()
