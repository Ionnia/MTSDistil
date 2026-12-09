"""Supplementary sensitivity by school photo. Retain both primary test sets in full."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
from statistics import quantiles

from benchmark_scale import BLOCKS, HERE, configs, lines, location, paired, plan, read, require
from measure import write_json
from replay import distance, normalize, markdown


def observations(folder, split):
    manifest, pages, blocks = plan(split)
    outputs = []
    for name in configs(split):
        values = {}
        for block in BLOCKS:
            raw = lines(location(folder, split, block, name) / "predictions.jsonl")
            require([r["image"] for r in raw] == blocks[block], block)
            for row in raw:
                key = row["image"]
                require(key not in values and pages[key] == row["page"] and
                        manifest["samples"][key]["group"] == row["group"] and
                        manifest["samples"][key]["reference"] == row["reference"] and
                        markdown(normalize(row["prediction"])) == row["markdown"], key)
                values[key] = row
        require(values.keys() == pages.keys(), name)
        outputs.append(values)
    old, new = outputs
    records = []
    for key, page in pages.items():
        source = manifest["samples"][key]
        if source["group"] != "text":
            continue
        require(old[key]["data_url_sha256"] == new[key]["data_url_sha256"], key)
        ref = normalize(source["reference"])
        records.append(dict(id=key, page=page, chars=len(ref), old=distance(ref, old[key]["markdown"]),
                            new=distance(ref, new[key]["markdown"])))
    return records


def counts(group):
    return dict(better=sum(r["new"] < r["old"] for r in group),
                same=sum(r["new"] == r["old"] for r in group),
                worse=sum(r["new"] > r["old"] for r in group))


def interval(points):
    cuts = quantiles(points, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def summarize(rows, bootstrap=True):
    by_page = defaultdict(Counter)
    for row in rows:
        by_page[row["page"]].update(n=1, chars=row["chars"], old=row["old"], new=row["new"],
                                    old_exact=int(row["old"] == 0), new_exact=int(row["new"] == 0))
    totals = Counter()
    for page_totals in by_page.values():
        totals.update(page_totals)
    result = dict(**totals, pages=len(by_page), lines_change=counts(rows),
                  pages_change=counts(by_page.values()), old_cer=totals["old"]/totals["chars"],
                  new_cer=totals["new"]/totals["chars"],
                  delta_pp=100*(totals["new"]-totals["old"])/totals["chars"])
    if bootstrap:
        rng = random.Random(42)
        population = [(v["chars"], v["old"], v["new"]) for v in by_page.values()]
        draws = []
        for _ in range(10000):
            chars, a, b = map(sum, zip(*rng.choices(population, k=len(population))))
            draws.append((a/chars, b/chars, 100*(b-a)/chars))
        result["old_ci95"], result["new_ci95"], result["delta_pp_ci95"] = map(interval, zip(*draws))
    return result, [dict(page=k, **v) for k, v in by_page.items()]


def collect(folder):
    result = {}
    for split in ("test", "russian"):
        rows = observations(folder, split)
        overall, pages = summarize(rows, split == "russian")
        entry = result[split] = dict(all=overall, by_photo=pages)
        require((len(rows), len(pages)) == ((24, 8) if split == "test" else (426, 142)), split)
        summary = read(folder / split / "summary.json")
        for prefix, name in zip(("old", "new"), configs(split), strict=True):
            values = summary["runs"][name]["markdown"]["text"]
            require((values["chars"], values["edits"], values["exact"]) ==
                    (overall["chars"], overall[prefix], overall[prefix+"_exact"]), name)
        if split == "test":
            page = "ru-2807.jpg"
            subset = [r for r in rows if r["page"] == page]
            require(len(subset) == 3, page)
            entry["ru_2807_only"], _ = summarize(subset, False)
            entry["ru_2807_rows"] = subset
            entry["without_ru_2807"], _ = summarize([r for r in rows if r["page"] != page], False)
        else:
            tags = {r["id"]: r for r in lines(paired.MANIFEST)}
            previous = read(paired.HERE / "summary.json")
            require(overall["delta_pp_ci95"] == summary["paired_markdown"]["text"]["cer_delta_pp_ci95"],
                    "paired resampling")
            for key, n, predicate in [
                ("foreign_center", 199, lambda r: bool(r["foreign_categories"])),
                ("no_foreign_center", 227, lambda r: not r["foreign_categories"]),
                ("novel", 415, lambda r: r["novel"]),
            ]:
                subset = [r for r in rows if predicate(tags[r["id"]])]
                require(len(subset) == n, key)
                entry[key], _ = summarize(subset)
            worst = max(rows, key=lambda r: r["new"] - r["old"])
            entry["largest_edit_increase"] = worst
            entry["without_largest_increase"], _ = summarize([r for r in rows if r["id"] != worst["id"]])
            for key in ("all", "foreign_center", "no_foreign_center", "novel"):
                baseline = previous[key]["ce"]
                require(entry[key]["old_cer"] == baseline["cer"] and
                        entry[key]["old_ci95"] == baseline["cer_ci95"], key)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = args.out / "sensitivity.json"
    report = collect(args.out)
    if args.check:
        require(read(path) == report, path)
    else:
        write_json(path, report)
