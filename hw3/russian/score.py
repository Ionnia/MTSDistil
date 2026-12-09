"""Validate raw sessions and compute the prespecified paired page bootstrap from tracked files."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import random
from statistics import quantiles
from pathlib import Path

from paired import BASE, CE, BLOCKS, design
from prepare import DATA, HERE, lines, require, sha
from report import block_data, metrics
from measure import ocr
from replay import distance, markdown, normalize

REPS, SEED = 10000, 42


def interval(values):
    cuts = quantiles(values, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def resample(pages):
    # One shared vector of page indices per draw, recomputing the ratio of totals.
    rng = random.Random(SEED)
    population = [(p["chars"], p["base"], p["ce"]) for p in pages]
    for _ in range(REPS):
        chars, base, ce = map(sum, zip(*rng.choices(population, k=len(population))))
        yield base / chars, ce / chars, 100 * (ce - base) / chars


def previous():
    pages = defaultdict(Counter)
    for block in BLOCKS:
        path = HERE.parent / "session/test" / block / "225-on/predictions.jsonl"
        for r in lines(path):
            if r["group"] == "text":
                ref = normalize(r["reference"])
                require(markdown(normalize(r["prediction"])) == r["markdown"], r["image"])
                edits = distance(ref, r["markdown"])
                pages[r["page"]].update(n=1, chars=len(ref), ce=edits, exact=int(edits == 0))
    total = sum(pages.values(), Counter())
    require((len(pages), total["n"], total["chars"], total["ce"]) == (8, 24, 1039, 158), "previous")
    return dict(pages=len(pages), lines=total["n"], chars=total["chars"], edits=total["ce"],
                exact=total["exact"], cer=total["ce"]/total["chars"],
                cer_ci95=interval(v[1] for v in resample(list(pages.values()))))


def changes(records):
    counts = Counter("better" if r["ce"] < r["base"] else
                     "worse" if r["ce"] > r["base"] else "equal" for r in records)
    return dict(better=counts["better"], equal=counts["equal"], worse=counts["worse"],
                better_fraction=counts["better"] / len(records))


def summarize(records, previous_cer):
    pages = defaultdict(Counter)
    for r in records:
        pages[r["page"]].update(n=1, chars=r["chars"], base=r["base"], ce=r["ce"],
                                base_exact=int(r["base"] == 0), ce_exact=int(r["ce"] == 0))
    pages = [dict(page=page, **p) for page, p in pages.items()]
    ci = list(map(interval, zip(*resample(pages))))
    chars = sum(p["chars"] for p in pages)
    summary = dict(n=len(records), pages=len(pages), chars=chars, lines_change=changes(records),
                   pages_change=changes(pages), max_edits_at_15_percent=15*chars//100)
    for i, key in enumerate(("base", "ce")):
        edits = sum(p[key] for p in pages)
        raw = [r[key + "_raw"] for r in records]
        summary[key] = dict(edits=edits, exact=sum(p[key + "_exact"] for p in pages),
                            cer=edits/chars, cer_ci95=ci[i], raw_edits=sum(raw),
                            raw_exact=raw.count(0), raw_cer=sum(raw)/chars)
    summary.update(delta_pp=100*(summary["ce"]["edits"] - summary["base"]["edits"])/chars,
                   delta_pp_ci95=ci[2], ce_minus_previous_pp=100*(summary["ce"]["cer"]-previous_cer),
                   ce_meets_15_percent=summary["ce"]["edits"] <= summary["max_edits_at_15_percent"])
    return summary, pages


def collect(out, verify_images):
    rows, manifest, pages, images, models = design()
    data, sessions = {BASE: {}, CE: {}}, {BASE: [], CE: []}
    hashes = {}
    last = 0
    samples = 0
    for block, configs in BLOCKS.items():
        for name in configs:
            folder = out / "evidence" / block / name
            records, details, weight_bytes = block_data(
                folder, "russian", block, name, images[block], manifest, pages, models[name])
            require(last <= details["from"] < details["to"], folder)
            last = details["to"]
            samples += len(lines(folder / "memory.jsonl"))
            sessions[name].append(dict(block=block, weights_bytes=weight_bytes, **details))
            for r in records:
                ident = r["image"]
                require(hashes.setdefault(ident, r["data_url_sha256"]) == r["data_url_sha256"], ident)
                data[name][ident] = r
    require(len(set(hashes.values())) == len(rows), "duplicate data URL")
    paired, limited = [], []
    for r in rows:
        key = r["id"]
        if verify_images:
            source = DATA / r["image"]
            require(sha(source) == r["sha256"], source)
            url = ocr.image_url(source, ocr.LARGE)
            require(hashlib.sha256(url.encode()).hexdigest() == hashes[key], key)
        ref = normalize(r["reference"])
        item = dict(page=r["page"], chars=len(ref), novel=r["novel"],
                    foreign=bool(r["foreign_categories"]))
        for name, prefix in [(BASE, "base"), (CE, "ce")]:
            pred = data[name][key]
            item[prefix] = distance(ref, pred["markdown"])
            item[prefix+"_raw"] = pred["edits"]
        if data[BASE][key]["finish_reason"] == "length":
            limited.append(dict(id=key, chars=len(ref), base=item["base"], ce=item["ce"]))
        paired.append(item)
    runs = {k: dict(sessions=sessions[k], **metrics(list(d.values()))) for k, d in data.items()}
    return paired, dict(memory_samples=samples, runs=runs, base_at_token_limit=limited)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE)
    cli.add_argument("--images", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    records, summary = collect(args.out, args.images)
    summary["bootstrap"] = dict(replicates=REPS, seed=SEED, unit="photo")
    summary["previous_ce"] = previous()
    pages = []
    for name, subset in (("all", records), ("novel", [r for r in records if r["novel"]]),
                         ("foreign_center", [r for r in records if r["foreign"]]),
                         ("no_foreign_center", [r for r in records if not r["foreign"]])):
        result, group = summarize(subset, summary["previous_ce"]["cer"])
        print(name, json.dumps(result))
        summary[name] = result
        pages.extend(dict(subset=name, **p) for p in group)
    for file, value in (("summary.json", json.dumps(summary, ensure_ascii=False, indent=2)+"\n"),
                        ("pages.jsonl", "".join(json.dumps(p)+"\n" for p in pages))):
        target = args.out / file
        if args.check:
            require(target.read_text() == value, target)
        else:
            target.write_text(value)


if __name__ == "__main__":
    main()
