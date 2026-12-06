"""Run one workload in its own process group with macOS memory headroom checks."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

GIB = 1 << 30


def snapshot():
    stats = subprocess.check_output(["vm_stat"], text=True)
    pages = {key: int(value) for key, value in re.findall(r"^([^:\n]+):\s*(\d+)\.", stats, re.M)}
    page_size = int(re.search(r"page size of (\d+) bytes", stats)[1])
    free = pages["Pages free"] + pages["Pages speculative"]
    # Inactive pages may need reclaiming. Bound their contribution by the file cache.
    reclaim_est = min(pages["Pages inactive"], pages["File-backed pages"])
    swap = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    used, unit = re.search(r"used\s*=\s*([\d.]+)([KMGT])", swap).groups()
    pressure = subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True)
    return {"headroom_est_bytes": (free + reclaim_est) * page_size, "pressure_level": int(pressure),
            "swap_used_bytes": round(float(used) * 1024 ** ("KMGT".index(unit) + 1)),
            "swapout_pages": pages["Swapouts"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if sys.platform != "darwin" or not args.command:
        parser.error("requires macOS and a command")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    lock = Path(__file__).resolve().parents[1] / ".local/mac-model.lock"
    lock.parent.mkdir(exist_ok=True)
    def interrupt(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    with lock.open("a") as handle, args.log.open("x") as output:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        proc = None
        try:
            while True:
                mem = snapshot()
                output.write(json.dumps({"time": time.time(), **mem}) + "\n")
                output.flush()
                if proc is None:
                    initial = mem
                reserve = (10 if proc is None else 5) * GIB
                if (mem["pressure_level"] != 1 or mem["headroom_est_bytes"] < reserve
                        or mem["swapout_pages"] > initial["swapout_pages"]
                        or mem["swap_used_bytes"] != 0):
                    raise SystemExit(f"Stopped by memory guard: {mem}")
                if proc is None:
                    proc = subprocess.Popen(args.command, start_new_session=True)
                elif proc.poll() is not None:
                    raise SystemExit(proc.returncode)
                time.sleep(0.5)
        finally:
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    time.sleep(0.2)
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()


if __name__ == "__main__":
    main()
