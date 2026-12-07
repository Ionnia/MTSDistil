"""Check each Metal session, recompute exact match, CER and paired confidence intervals."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import random
import re
from statistics import quantiles

from benchmark_scale import (BLOCKS, HERE, SPLITS, configs, inputs, location, models, paired,
                             plan, require)
from formula_spacing import sign_spacing_only
from measure import ocr, write_json, read
from replay import distance, evaluate, normalize
from report import block_data, metrics

# Each control word (including its backslash) consumes a maximal run of ASCII letters.
# A control symbol consumes the next character, including escaped braces and dollars.
TOKEN = re.compile(r"\\(?:[A-Za-z]+|[\s\S])|[\s\S]")
CLASSES = ("exact", "sign_spacing_only", "delimiters", "braces", "controls", "other")


def diagnose(reference, answer):
    if reference == answer:
        return "exact"
    if sign_spacing_only(reference, answer):
        return "sign_spacing_only"
    tokens = TOKEN.findall(answer)
    if tokens.count("$") != 2 or tokens[0] != "$" or tokens[-1] != "$" or len(tokens) < 3:
        return "delimiters"
    depth = 0
    for token in tokens[1:-1]:
        depth += (token == "{") - (token == "}")
        if depth < 0:
            return "braces"
    if depth:
        return "braces"

    def commands(text):
        return [t for t in TOKEN.findall(text) if t.startswith(chr(92))]

    return "controls" if commands(reference) != commands(answer) else "other"


def quality(rows, formatted):
    groups = evaluate(rows, formatted)["groups"]
    result = {}
    for group, scores in groups.items():
        if not scores["n"]:
            continue
        result[group] = dict(scores, cer=scores["edits"]/scores["chars"],
                             exact_fraction=scores["exact"]/scores["n"])
        if group == "formula":
            ids = {key: [] for key in CLASSES}
            for r in rows:
                if r["group"] == group:
                    text = r["markdown"] if formatted else normalize(r["prediction"])
                    ids[diagnose(normalize(r["reference"]), text)].append(r["image"])
            require(len(ids["exact"]) == scores["exact"], "exact count")
            result[group]["diagnostics"] = {key: len(value) for key, value in ids.items()}
            result[group]["images"] = ids
    return result


def deltas(pairs, bootstrap):
    pages = defaultdict(Counter)
    changes = Counter()
    for a, b in pairs:
        ref = normalize(a["reference"])
        first, second = (distance(ref, r["markdown"]) for r in (a, b))
        pages[a["page"]].update(n=1, chars=len(ref), edits=second-first,
                                exact=int(second == 0)-int(first == 0))
        changes.update(became_exact=int(first > 0 and second == 0), lost_exact=int(second > 0 and first == 0),
                       fewer_edits=int(second < first), more_edits=int(second > first))
    values = [(p["n"], p["chars"], p["edits"], p["exact"]) for p in pages.values()]

    def difference(sample):
        n, chars, edits, exact = map(sum, zip(*sample))
        return 100*edits/chars, 100*exact/n

    cer, exact = difference(values)
    report = dict(units=len(values), n=len(pairs), cer_delta_pp=cer, exact_delta_pp=exact, **changes)
    if bootstrap:
        rng = random.Random(42)
        draws = [difference(rng.choices(values, k=len(values))) for _ in range(10000)]
        for name, vals in zip(("cer", "exact"), zip(*draws)):
            cuts = quantiles(vals, n=40, method="inclusive")
            report[name+"_delta_pp_ci95"] = [cuts[0], cuts[-1]]
    return report


def collect(out, split, control, images):
    manifest, pages, blocks = plan(split)
    names = configs(split)[:1] if control else configs(split)
    rows, runs, expected_hashes = {}, {}, {}
    order = []
    for name in names:
        rows[name], sessions = {}, {}
        for block in BLOCKS:
            folder = location(out, split, block, name)
            data, detail, size = block_data(folder, split, block, name, blocks[block], manifest, pages,
                                            models(name))
            sessions[block] = detail
            order.append((detail["from"], detail["to"], block, name))
            for r in data:
                key = r["image"]
                require(key not in rows[name], key)
                digest = r["data_url_sha256"]
                require(expected_hashes.setdefault(key, digest) == digest, key)
                rows[name][key] = r
        require(rows[name].keys() == manifest["samples"].keys(), name)
        records = list(rows[name].values())
        runs[name] = dict(weights_bytes=size, sessions=sessions, all=metrics(records),
                          peak_rss_bytes=max(s["peak_rss_bytes"] for s in sessions.values()),
                          raw=quality(records, False), markdown=quality(records, True))
    require(len(set(expected_hashes.values())) == len(manifest["samples"]), "duplicate data URL")
    if images:
        for key, (path, _, _, _) in inputs(split, manifest).items():
            url = ocr.image_url(path, ocr.LARGE)
            require(hashlib.sha256(url.encode()).hexdigest() == expected_hashes[key], key)
    last = 0
    for start, end, _, _ in sorted(order):
        require(last <= start < end, "overlap")
        last = end
    if split == "dev":
        require([(block, name) for _, _, block, name in sorted(order)] ==
                [(block, name) for block in BLOCKS for name in (names if block == "first" else names[::-1])],
                "dev order")
    result = dict(runs=runs)
    if not control:
        left, right = (rows[name] for name in names)
        # Bootstrap in the original manifest order for exact replay of the Russian comparison.
        groups = defaultdict(list)
        for key in pages:
            groups[left[key]["group"]].append((left[key], right[key]))
        result["paired_markdown"] = {g: deltas(pairs, split in ("russian", "test-extra"))
                                     for g, pairs in groups.items()}
        if split == "russian":
            subset = [(left[r["id"]], right[r["id"]]) for r in paired.lines(paired.MANIFEST) if r["novel"]]
            require(len(subset) == 415, "novel")
            result["paired_markdown"]["novel_415"] = deltas(subset, True)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["prior", "control", "dev", "test"])
    cli.add_argument("--out", type=Path, default=HERE)
    cli.add_argument("--images", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    splits = {"prior": SPLITS[1:-1], "control": ["test-extra"], "dev": ["dev"], "test": SPLITS[1:]}
    for split in splits[args.phase]:
        control = args.phase in ("prior", "control")
        result = collect(args.out, split, control, args.images)
        for name, run in result["runs"].items():
            print(split, name, {k: (v["n"], v["edits"], v["chars"], v["exact"], v.get("diagnostics"))
                                for k, v in run["markdown"].items()})
        path = args.out / split / ("control.json" if control else "summary.json")
        if args.check:
            require(result == read(path), path)
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            write_json(path, result)


if __name__ == "__main__":
    main()
