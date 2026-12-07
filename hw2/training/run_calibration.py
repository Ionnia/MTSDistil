"""Run the independent pruning calibration on an available second accelerator."""

from pathlib import Path
import os
import subprocess
import sys
import json

matches = sorted(Path("/kaggle/input").rglob("calib.jsonl"))
if len(matches) != 1:
    raise ValueError(matches)
os.environ["OCR_DATA"] = str(matches[0].parent)
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "transformers==4.57.3",
        "peft==0.17.1",
    ],
    check=True,
)
import torch
from experiment import OUT, save, prepare

save(
    OUT / "devices.json",
    {
        "n": torch.cuda.device_count(),
        "name": torch.cuda.get_device_name(0),
        "vram": torch.cuda.get_device_properties(0).total_memory,
        "torch": torch.__version__,
    },
)
print((OUT / "devices.json").read_text(), flush=True)
prepare()
