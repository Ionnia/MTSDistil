"""Sample macOS host load during an ongoing replay. No Simulator API calls."""
import json
import os
from pathlib import Path
import sys
import time

folder = Path(sys.argv[1])
with (folder / "load.jsonl").open("x") as stream:
    while True:
        with (folder / "rows.jsonl").open() as rows:
            count = sum(1 for _ in rows)
        print(json.dumps(dict(time=time.time(), rows=count, loadavg=os.getloadavg())),
              file=stream, flush=True)
        if (folder / "app.log.gz").exists() or time.time() - (folder / "memory.jsonl").stat().st_mtime > 20:
            break
        time.sleep(15)
