"""Сверить качество ДЗ3 с полными ответами CE F16/Q8 из эксперимента без кэша."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hw2"))
from formula_spacing import sign_spacing_only
from precision_report import report
from replay import normalize

ROOT = HERE.parent / "hw2/precision/trained"


def read(path):
    return json.loads(path.read_text())


def compare(name, subset, expected):
    folder = ROOT / subset
    manifest = read(folder / "manifest.json")
    selection = read(ROOT / "selection.json")
    if (selection["selected"] != "ce-q8" or manifest["image_tokens"] != 225 or
            any(manifest["models"][k] != v for k, v in selection["models"].items())):
        raise ValueError("Не совпадает выбранная пара или число токенов")
    # report перепроверяет порядок, эталоны, логи, кэш, сырой ответ и Markdown.
    scores, formatted = report(folder)
    if scores != read(folder / "summary.json"):
        raise ValueError(f"Сводка не воспроизводится для {name}")
    answers = {c: {r["image"]: r["markdown"] for r in formatted if r["config"] == c}
               for c in ("ce-f16", "ce-q8")}
    samples = manifest["samples"]
    f16, q8 = [scores["measurements"][c]["quality"]["markdown"] for c in answers]
    if {g: s["n"] for g, s in q8.items()} != expected:
        raise ValueError("Отличается состав выборки")
    print(f"\n## {name}\n")
    print("| Критерий | Факт | Порог | Разрыв до цели |")
    print("|---|---:|---:|---:|")
    for group, title, pct in [("text", "Текст", 15), ("mixed", "Смешанные", 25)]:
        if group not in q8:
            print(f"| {title} | нет строк | ≤ {pct}% | неизвестно |")
            continue
        s = q8[group]
        n, edits = s["chars"], s["edits"]
        limit = n * pct // 100
        print(f"| {title}, правки | {edits}/{n} = {edits/n:.2%} | ≤ {limit} | {max(0, edits-limit)} |")
    n = q8["text"]["chars"]
    delta = q8["text"]["edits"] - f16["text"]["edits"]
    print(f"| Текст к CE F16, правки | {delta:+d} ({delta*100/n:+.2f} п.п.) | ≤ +{n//100} | {max(0, delta-n//100)} |")
    n, exact = q8["formula"]["n"], q8["formula"]["exact"]
    limit = (n * 80 + 99) // 100
    print(f"| Точные формулы | {exact}/{n} = {exact/n:.2%} | ≥ {limit} | {max(0, limit-exact)} |")

    before, after = answers.values()
    changed = sorted(k for k in samples if before[k] != after[k])
    print(f"\nРазличных ответов у CE F16 и CE Q8 — {len(changed)} из {len(samples)}.")
    selected = read(HERE / "session/selection.json")["selected"]
    split = "test" if subset == "test" else "retro"
    session = read(HERE / "session" / split / "summary.json")
    controls = {selected: q8}
    if split == "test":
        controls["ce-f16-" + selected] = f16
    for key, expected_quality in controls.items():
        if session[key]["changed_vs_hw2_225_off"] or session[key]["quality"]["markdown"] != expected_quality:
            raise ValueError(f"Пересчитайте пороги для нового режима {key}")
    print("Идентификаторы расхождений — " + ", ".join(f"`{key}`" for key in changed) + ".")
    if split == "test":
        print("На публичном тесте в [режиме с кэшем](session/test/summary.json) обе модели "
              "повторили свои ответы без кэша. Пороги и разрывы для них те же.")
        text = q8["text"]
        pages = scores["measurements"]["ce-q8"]["page_quality"]
        leave_one = [(text["edits"]-p["text"]["edits"])/(text["chars"]-p["text"]["chars"])
                     for p in pages.values() if "text" in p]
        print(f"При исключении по одной из {len(leave_one)} школьных страниц CER текста составляет "
              f"{min(leave_one):.2%}–{max(leave_one):.2%}. Это проверка чувствительности.")
    else:
        print("На [личных строках с кэшем](session/retro/summary.json) CE Q8 повторила свои ответы "
              "без кэша. Относительное сравнение с CE F16 на этом наборе проведено без кэша.")
    print("\n### Все несовпадения формул CE Q8\n")
    print("Метка указывает проверенное различие в записи. Остальные случаи требуют сверки с оригиналом. "
          "Ни одной дополнительной строки в точные совпадения не засчитываю.\n")
    print("| Строка | Эталон | Ответ | Различие |")
    print("|---|---|---|---|")
    for key, row in sorted(samples.items()):
        ref, answer = normalize(row["reference"]), after[key]
        if row["group"] != "formula" or ref == answer:
            continue
        if sign_spacing_only(ref, answer):
            label = "пробелы около знаков"
        elif answer.lower() == ref.lower():
            label = "регистр"
        elif answer.replace(r"\sin(", "sin(") == ref:
            label = r"`\sin`"
        else:
            label = "сверить"
        cells = [Path(key).stem, ref, answer]
        print("| " + " | ".join("`" + x.replace("|", r"\|") + "`" for x in cells) + f" | {label} |")


if __name__ == "__main__":
    print("# Проверка качества полной CE Q8/Q8\n")
    print("Общие условия для модели и контроля CE F16/F16 — 225 визуальных токенов, кэш отключён, "
          "одинаковый Markdown. Допуски по числу правок округлены вниз, по точным формулам вверх. "
          "Числа получены [скриптом](check_quality.py) из [сохранённых запусков](../hw2/precision/trained/).")
    compare("Публичный тест", "test", {"text": 24, "formula": 24})
    compare("Личные страницы", "ce-private", {"text": 40, "formula": 38, "mixed": 23})
