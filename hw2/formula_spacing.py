"""Conservative diagnostic for ASCII spaces around arithmetic signs in simple inline math."""
import json
import re

from precision_matrix import BASE
from precision_report import markdown, normalize


# Intentionally tiny grammar. In particular reject \text, control spaces, comments,
# custom macros and multiline output, even if visually they might look harmless.
SIMPLE = re.compile(r"\$(?:[a-zA-Z0-9 {}()+*/^_=.,-]|\\(?:frac|angle|alpha|cup|cap)(?![a-zA-Z]))+\$")
SIGN = re.compile(r" *([=+-]) *")


def sign_spacing_only(reference, answer):
    """Exclude exact matches. Keep all non-sign spacing, including command delimiters."""
    if reference == answer or not SIMPLE.fullmatch(reference) or not SIMPLE.fullmatch(answer):
        return False
    for text in (reference, answer):
        depth = 0
        for char in text:
            depth += (char == "{") - (char == "}")
            if depth < 0:
                return False
        if depth:
            return False
    return SIGN.sub(r"\1", reference) == SIGN.sub(r"\1", answer)


def audit_folder(folder):
    """Evaluate all 38 private formulas once per variant, before and after Markdown."""
    manifest = json.loads((folder / "manifest.json").read_text())
    scores = json.loads((folder / "summary.json").read_text())["measurements"]
    result = {}
    for config, score in scores.items():
        rows = {}
        for block in ("first", "second"):
            path = folder / block / config / "predictions.jsonl"
            if config in ("fp16", "q8") and config not in manifest["blocks"][block]["configs"]:
                path = BASE / block / "predictions.jsonl"
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if row["config"] != config or row["group"] != "formula":
                    continue
                if row["image"] in rows or row["reference"] != manifest["samples"][row["image"]]["reference"]:
                    raise ValueError("Repeated formula or unexpected reference")
                rows[row["image"]] = (normalize(row["reference"]), normalize(row["prediction"]))
        if len(rows) != 38:
            raise ValueError(f"Incomplete formula set for {config}")
        result[config] = {}
        for stage in ("raw", "markdown"):
            exact, spacing = 0, []
            for key, (ref, prediction) in rows.items():
                answer = markdown(prediction) if stage == "markdown" else prediction
                exact += ref == answer
                if sign_spacing_only(ref, answer):
                    spacing.append({"image": key, "reference": ref, "answer": answer})
            if exact != score["quality"][stage]["formula"]["exact"]:
                raise ValueError(f"Exact match drift for {config}")
            result[config][stage] = {"strict": exact, "spacing_only": spacing, "remaining": 38-exact-len(spacing)}
    return result


if __name__ == "__main__":
    assert sign_spacing_only(r"$P(A\cup B) = 1 + 2-3$", r"$P(A\cup B)=1+2 - 3$")
    for ref, pred in [(r"$\text{a + b} = 1$", r"$\text{a+b}=1$"),
                      (r"$A\cup B = 1$", r"$A\cupB=1$"),
                      (r"$A\ B = 1$", r"$A\ B=1$"),
                      ("$a = 2$", "$a=3$"), ("$a - b$", "$a+b$"),
                      ("$y_t = z$", "$yt=z$"), ("$a=b$", "$a=b$")]:
        assert not sign_spacing_only(ref, pred), (ref, pred)
