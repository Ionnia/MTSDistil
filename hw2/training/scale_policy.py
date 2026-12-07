"""Frozen 12k sampling schedule and dev-only selection rule. No GPU imports."""

from collections import Counter
import hashlib
import math
import random

BRANCH = "full-ce-12k"
CHECKS = (0, 250, 500, 750)
BATCH = 16
MICRO = 4
GROUPS = ("text", "formula", "mixed")
WEIGHTS = {"text": 1.0, "formula": 1.5, "mixed": 1.0}
WARM = {
    "adapter_model.safetensors": "f798c777180d8eb1aacc521f0bce8e1a2284d1a5daca8a228629fb7d439233bb",
    "adapter_config.json": "d03e5d2383178f881774cb8959e8678c2a2f538bd2ecff0856bbc8b6e2eb577e",
}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan(train):
    if Counter(r["group"] for r in train) != {g: 4000 for g in GROUPS}:
        raise ValueError("Expected 4000 examples per group")
    if len({r["id"] for r in train}) != 12000:
        raise ValueError("Repeated train ID")
    shuffled = list(train)
    random.Random(43).shuffle(shuffled)
    return [shuffled[i : i + BATCH] for i in range(0, len(train), BATCH)]


def rate(step):
    if not 1 <= step <= CHECKS[-1]:
        raise ValueError(step)
    if step <= 30:
        return 6e-5 * step / 30
    return 1e-5 + 2.5e-5 * (1 + math.cos(math.pi * (step - 30) / (CHECKS[-1] - 30)))


def summarize(records):
    groups = {}
    for r in records:
        g = groups.setdefault(r["group"], Counter())
        g.update(
            n=1,
            exact=int(r["edits"] == 0),
            raw_exact=int(r["raw_edits"] == 0),
            edits=r["edits"],
            raw_edits=r["raw_edits"],
            chars=r["chars"],
        )
    for g in groups.values():
        g["cer"] = g["edits"] / g["chars"]
    return groups


def select(dev):
    if set(dev) != set(CHECKS):
        raise ValueError("Missing dev checkpoint")
    base = dev[0]
    candidates = []
    for index, step in enumerate(CHECKS):
        score = dev[step]
        if any(score[g]["n"] != 152 for g in GROUPS):
            raise ValueError("Dev must include 24 + 128 examples per group")
        guarded = all(
            score[g]["cer"] <= base[g]["cer"] + 0.01 for g in ("text", "mixed")
        )
        candidates.append(
            dict(
                name=BRANCH,
                epoch=index,
                step=step,
                guarded=guarded,
                passed=guarded and score["formula"]["exact"] > base["formula"]["exact"],
                formula_exact=score["formula"]["exact"],
                formula_cer=score["formula"]["cer"],
                text_cer=score["text"]["cer"],
                mixed_cer=score["mixed"]["cer"],
            )
        )
    winner = max(
        candidates[1:],
        key=lambda c: (
            c["passed"],
            c["guarded"],
            c["formula_exact"],
            -c["formula_cer"],
            -c["mixed_cer"],
            -c["text_cer"],
            -c["step"],
        ),
    )
    return dict(
        winner=winner,
        candidates=candidates,
        dev_accepted=winner["passed"],
        diagnostic_only=not winner["passed"],
        production_accepted=False,
        baseline="full-ce/adapter-epoch3",
        dev_splits=["dev", "dev-extra"],
    )
