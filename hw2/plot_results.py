"""Пересчитать данные графиков ДЗ2. Для --check нужен только Python 3.11+."""
import argparse
import csv
import io
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
TRAINED = ROOT / "precision/trained"
PUBLIC = ROOT / "training/results"
sys.path.insert(0, str(ROOT.parent / "hw3"))
from replay import evaluate, p95
from training.audit_training import check_scores, read


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def gguf(directory, config, inputs):
    """Сверить пары изображений и восстановить показатели из отдельных ответов."""
    folder = TRAINED / directory
    manifest = read(folder / "manifest.json")
    saved = read(folder / "summary.json")["measurements"][config]
    expected = {r["id"]: {"group": r["group"], "reference": r["reference"],
                          "image_sha256": r["sha256"]} for r in inputs}
    if manifest["samples"] != expected or len(expected) != len(inputs):
        raise ValueError(f"Изменился состав выборки {directory}")
    rows = []
    for block in ("first", "second"):
        source = folder / block / config
        batch = jsonl(source / "predictions.jsonl")
        if [r["image"] for r in batch] != manifest["blocks"][block]["images"]:
            raise ValueError(f"Изменился порядок в {source}")
        if read(source / f"{config}.json")["weights_bytes"] != saved["weights_bytes"]:
            raise ValueError(f"Изменился размер весов в {source}")
        for r in batch:
            sample = expected[r["image"]]
            if (r["config"] != config or r["usage"]["prompt_tokens_details"]["cached_tokens"]
                    or any(r[k] != sample[k] for k in ("group", "reference"))
                    or not 0 < r["first_s"] <= r["total_s"]):
                raise ValueError(f"Несогласованный ответ {source}/{r['image']}")
            rows.append({**r, "block": block})
    if Counter(r["image"] for r in rows) != Counter(expected.keys()):
        raise ValueError(f"Пропуск или повтор в {folder}/{config}")
    quality = evaluate(rows, True)["groups"]
    for group, metrics in saved["quality"]["markdown"].items():
        counts = dict(quality[group])
        if {**counts, "cer": counts["edits"] / counts["chars"]} != metrics:
            raise ValueError(f"Расхождение метрик {config}/{group}")
    for field, label in (("first_s", "ttft"), ("total_s", "total")):
        values = [r[field] for r in rows]
        if (median(values) != saved["times"][label + "_median_s"]
                or p95(values) != saved["times"][label + "_p95_s"]):
            raise ValueError(f"Расхождение задержек {config}/{field}")
    if sum(r["usage"]["completion_tokens"] for r in rows) != saved["times"]["output_tokens"]:
        raise ValueError(f"Расхождение длины ответа {config}")
    return saved, rows


def paired(test):
    manifest = read(TRAINED / "test/manifest.json")
    configs = ("ce-f16", "ce-q8")
    for block, order in (("first", configs), ("second", configs[::-1])):
        design = manifest["blocks"][block]
        if len(design["images"]) != 24 or tuple(c for c in design["configs"] if c in configs) != order:
            raise ValueError(f"Другой порядок запуска в {block}")
    f16, q8 = [gguf("test", config, test)[1] for config in configs]
    by_id = {r["image"]: r for r in q8}
    pairs = []
    for a in f16:
        b = by_id[a["image"]]
        if a["block"] != b["block"]:
            raise ValueError(a["image"])
        row = dict(pair=len(pairs) + 1, block=a["block"], image=a["image"], group=a["group"],
                   same_prediction=int(a["prediction"] == b["prediction"]))
        for label, record in (("f16", a), ("q8", b)):
            row[label + "_tokens"] = record["usage"]["completion_tokens"]
            row[label + "_edits"] = record["edits"]
        for key in ("first", "total"):
            old, new = a[key + "_s"], b[key + "_s"]
            row[key + "_f16_ms"] = 1000 * old
            row[key + "_q8_ms"] = 1000 * new
            row[key + "_delta_ms"] = 1000 * (new - old)
        pairs.append(row)
    return pairs


def paired_csv(pairs):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=pairs[0].keys(), lineterminator="\n")
    writer.writeheader()
    for r in pairs:
        writer.writerow({k: f"{v:.6f}" if k.endswith("_ms") else v for k, v in r.items()})
    return stream.getvalue()


def describe(pairs):
    for block in ("all", "first", "second"):
        rows = [r for r in pairs if block == "all" or r["block"] == block]
        print(f"{block}   n={len(rows)}   совпали ответы {sum(r['same_prediction'] for r in rows)}")
        print(f"  токены F16/Q8   {sum(r['f16_tokens'] for r in rows)}/{sum(r['q8_tokens'] for r in rows)}")
        for key in ("first", "total"):
            delta = [r[key + "_delta_ms"] for r in rows]
            print(f"  {key}   Q8 раньше {sum(x < 0 for x in delta)}, позже {sum(x > 0 for x in delta)}, "
                  f"медиана Δ {median(delta):+.3f} мс")
            for config in ("f16", "q8"):
                times = [r[key + "_" + config + "_ms"] for r in rows]
                print(f"    {config}   p50/p95   {median(times):.3f}/{p95(times):.3f} мс")


def source_data():
    dev, test = [jsonl(PUBLIC / f"{split}.jsonl") for split in ("dev", "test")]
    if (Counter(r["group"] for r in dev) != {"text": 24, "formula": 24, "mixed": 24}
            or Counter(r["group"] for r in test) != {"text": 24, "formula": 24}):
        raise ValueError("Изменились размеры групп")
    training = {}
    for name in ("full-ce", "pruned-ce", "pruned-kd"):
        folder = PUBLIC / "learning" / name
        if Counter(r["epoch"] for r in read(folder / "steps.json")) != {1: 72, 2: 72, 3: 72}:
            raise ValueError(f"Изменились шаги в {folder}")
        training[name] = [check_scores(folder / f"dev-epoch{i}.jsonl", dev) for i in range(4)]
    precision = {}
    for name in ("ce-f16", "ce-q8", "ce-q5", "ce-q4", "kd-f16", "kd-q8", "kd-q4"):
        folder = name[:2] + "-dev" + ("-q5" if name == "ce-q5" else "")
        precision[name] = gguf(folder, name, dev)[0]
    # Цвета и подписи отражают зафиксированный отбор на dev.
    ce = {name: run["quality"]["markdown"] for name, run in precision.items()}
    if (read(TRAINED / "selection.json")["selected"] != "ce-q8"
            or ce["ce-q4"]["mixed"]["cer"] - ce["ce-q8"]["mixed"]["cer"] <= .01
            or ce["ce-q8"]["formula"]["exact"] - ce["ce-q5"]["formula"]["exact"] != 2):
        raise ValueError("Проверьте подписи к отбору по dev")
    return training, precision, paired(test)


INK, GRAY, GRID = "#142e43", "#405971", "#dbe4eb"
BLUE, TEAL, ORANGE = "#215baa", "#00766b", "#b4451c"


def number(value, fmt=".2f"):
    return format(value, fmt).replace(".", ",").replace("-", "−")


def canvas(plt, height, title, subtitle):
    fig = plt.figure(figsize=(11, height), facecolor="white")
    fig.text(.04, 1 - .42 / height, title, fontsize=19, weight="bold")
    fig.text(.04, 1 - .78 / height, subtitle, color=GRAY)
    return fig


def training_chart(plt, scores):
    fig = canvas(plt, 5.7, "Восстановление качества после удаления четырёх блоков ViT",
                 "Hugging Face FP16 до квантизации  ·  валидация на 24 текстовых строках и 24 формулах")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.09, right=.96, bottom=.235, top=.70, wspace=.25)
    styles = [("Полная, CE", BLUE, "o", "-"), ("ViT 28, CE", ORANGE, "s", "--"),
              ("ViT 28, CE + KD", TEAL, "D", ":")]
    for j, ax in enumerate(axes):
        if j == 0:
            ax.set_yscale("log")
            ax.set_yticks([10, 20, 50, 100, 200, 300], ["10", "20", "50", "100", "200", "300"])
            ax.set_ylim(7, 385)
            ax.minorticks_off()
        else:
            ax.set_yticks(range(0, 11, 2))
            ax.set_ylim(-.6, 10)
        ax.set_title(["CER текста, %  ·  логарифмическая шкала", "Точные формулы из 24"][j],
                     loc="left", pad=12, fontsize=12, weight="bold")
        ax.set_xticks([0, 72, 144, 216])
        ax.set_xlabel("Шаг обучения", labelpad=7)
        ax.set_xlim(-9, 267)
        ax.grid(axis="y", color=GRID)
        for i, (epochs, style) in enumerate(zip(scores.values(), styles, strict=True)):
            label, color, marker, line = style
            values = [100 * s["text"]["cer"] if not j else s["formula"]["exact"] for s in epochs]
            ax.plot([0, 72, 144, 216], values, color=color, marker=marker, ls=line, lw=2.4,
                    ms=[8, 10, 6][i], mec="white", mew=.9, label=label)
            if not j or i != 2:
                dy = (0, -8, 8)[i] if not j else 0
                ax.annotate(number(values[-1]) if not j else str(values[-1]), (216, values[-1]),
                            (9, dy), textcoords="offset points", va="center", weight="bold",
                            color=INK if j and i == 1 else color)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .028), frameon=False, ncol=3, handlelength=3)
    return fig


def precision_chart(plt, scores):
    fig = canvas(plt, 6.5, "Размер, задержка и качество обученных моделей",
                 "GGUF  ·  M4 Pro  ·  72 строки валидации  ·  в каждой группе по 24 строки")
    cols = [("Веса, ГБ", 4.6, ".3f"), ("Конец, p95, мс", 940, ".0f"),
            ("CER смешанных, %", 26, ".2f"), ("Точные формулы", 10, "d")]
    lefts = [.19, .39, .59, .80]
    axes = [fig.add_axes([x, .19, .18, .58]) for x in lefts]
    positions = [0, 1, 2, 3, 4.9, 5.9, 6.9]
    for j, (ax, (title, scale, fmt)) in enumerate(zip(axes, cols, strict=True)):
        ax.set_xlim(0, scale * 1.56)
        ax.set_ylim(7.45, -.55)
        ax.set_axis_off()
        ax.set_title(title, fontsize=12, loc="left", pad=10, weight="bold")
        for (key, s), y in zip(scores.items(), positions, strict=True):
            q = s["quality"]["markdown"]
            value = (s["weights_bytes"] / 1e9, s["times"]["total_p95_s"] * 1000,
                     q["mixed"]["cer"] * 100, q["formula"]["exact"])[j]
            failed = (key, j) in {("ce-q4", 2), ("ce-q5", 3)}
            chosen = key == "ce-q8"
            color = ORANGE if failed else TEAL if chosen else "#7e9dbd"
            ax.barh(y, value, height=.43, color=color)
            ax.text(value + .055 * scale, y, number(value, fmt) + ("/24" if j == 3 else ""),
                    va="center", weight="bold" if chosen or failed else "normal",
                    color=color if chosen or failed else INK)
            if not j:
                name = key[3:].upper()
                ax.text(-.84, y, f"{name} / {'F16' if name == 'F16' else 'Q8'}",
                        transform=ax.get_yaxis_transform(), va="center", color=TEAL if chosen else INK,
                        weight="bold" if chosen else "normal")
    fig.text(.04, .792, "Полная, CE", weight="bold", fontsize=12)
    fig.text(.04, .44, "ViT 28, CE + KD", weight="bold", fontsize=12)
    fig.text(.04, .105, "Выбрана полная CE Q8/Q8.", color=TEAL, weight="bold")
    mixed = {k: s["quality"]["markdown"]["mixed"]["cer"] for k, s in scores.items()}
    increase = number(100 * (mixed["ce-q4"] - mixed["ce-q8"]))
    fig.text(.04, .044, f"При замене декодера Q8 на Q4 CER смешанных строк вырос на {increase} п.п. "
             "При замене на Q5 потеряны две формулы.", color=ORANGE)
    return fig


def latency_chart(plt, pairs):
    fig = canvas(plt, 6.5, "Как квантизация меняет задержку на каждой строке",
                 "Полная CE  ·  M4 Pro  ·  48 строк теста  ·  время Q8/Q8 минус время F16/F16, мс")
    axes = fig.subplots(2, 1)
    fig.subplots_adjust(left=.10, right=.958, bottom=.19, top=.75, hspace=.60)
    xs = [r["pair"] for r in pairs]
    split = sum(r["block"] == "first" for r in pairs)
    for j, ax in enumerate(axes):
        field = ("first", "total")[j] + "_delta_ms"
        values = [r[field] for r in pairs]
        colors = [TEAL if v < 0 else ORANGE for v in values]
        ax.set_xlim(.25, len(xs) + .75)
        ax.set_yticks([(-40, -20, 0, 20), (-300, -200, -100, 0)][j])
        ax.set_ylim([(-52, 35), (-300, 20)][j])
        ax.set_xticks([1, 6, 12, 18, 24, 30, 36, 42, 48] if j else [])
        ax.axvspan(split + .5, len(xs) + .75, color="#f0f5fa", zorder=-1)
        ax.grid(axis="y", color=GRID)
        ax.axhline(0, color=GRAY, lw=1.2)
        ax.vlines(xs, 0, values, color=colors, lw=1.7)
        ax.scatter(xs, values, c=colors, s=36, zorder=3)
        ax.axhline(median(values), color=INK, ls=(0, (4, 4)), lw=1.4)
        earlier = sum(v < 0 for v in values)
        later = sum(v > 0 for v in values)
        label = f"Первый текст позже на {later} из {len(xs)} строк" if not j else (
            f"Строка готова раньше в {earlier} из {len(xs)} случаев")
        ax.set_title(label, loc="left", pad=11, fontsize=13, weight="bold")
        ax.set_title(f"Медиана Δ {number(median(values), '+.1f')} мс", loc="right", pad=11,
                     fontsize=13, color=ORANGE if not j else TEAL, weight="bold")
    fig.text(.31, .087, "Сначала F16, затем Q8", ha="center", weight="bold")
    fig.text(.75, .087, "Сначала Q8, затем F16", ha="center", weight="bold")
    fig.text(.53, .031, "Номер пары соответствует порядку строк в тесте. Пунктир показывает медиану разностей.",
             ha="center", color=GRAY)
    return fig


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Сверить данные и paired.csv без отрисовки")
    cli.add_argument("--out", type=Path, default=ROOT / "figures")
    args = cli.parse_args()
    training, precision, pairs = source_data()
    describe(pairs)
    csv_path = args.out / "paired.csv"
    data = paired_csv(pairs).encode()
    if args.check:
        if csv_path.read_bytes() != data:
            raise SystemExit("Расхождение в paired.csv")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                         "axes.labelcolor": GRAY, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False, "axes.axisbelow": True,
                         "xtick.color": GRAY, "ytick.color": GRAY, "xtick.major.size": 0, "ytick.major.size": 0,
                         "xtick.major.pad": 6, "ytick.major.pad": 6})
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path.write_bytes(data)
    for name, chart, values in (("training", training_chart, training), ("precision", precision_chart, precision),
                                ("latency", latency_chart, pairs)):
        fig = chart(plt, values)
        fig.savefig(args.out / f"{name}.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
