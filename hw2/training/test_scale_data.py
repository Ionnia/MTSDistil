"""Regression tests for public-corpus filtering and held-out data checks."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from audit_scale_data import inspect_rows, sha, unpack
from scale_data import ALIASES, candidates, line, norm, select


class ScaleDataTests(unittest.TestCase):
    def test_alias_removed_before_selecting_groups(self):
        pair = next(iter(ALIASES.items()))
        photos = [
            dict(id=i, file_name=name.removeprefix("ru-"), width=500, height=200)
            for i, name in enumerate(pair)
        ]
        annotations = [
            dict(
                category_id=0,
                image_id=i,
                group_id=42,
                attributes={"translation": word},
                segmentation=[[x, 20, x + 90, 50]],
            )
            for i in (0, 1)
            for x, word in [(10, "Новая"), (120, "строка")]
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "annotations.json"
            path.write_text(json.dumps(dict(images=photos, annotations=annotations)))
            self.assertEqual([name for name, _ in candidates(path, set())], [pair[1]])

    def test_normalized_labels(self):
        self.assertEqual(norm("Ёлка,  живёт!"), norm("елка живет"))
        self.assertEqual(norm("$x +  y$"), norm("$x+y$"))
        self.assertNotEqual(norm("$A$"), norm("$a$"))
        self.assertNotEqual(norm("$x+y$"), norm("$x-y$"))

    def test_crop_filter(self):
        page = dict(width=500, height=200)
        words = [(10, 20, 100, 50, "Новая"), (120, 20, 210, 50, "строка")]
        self.assertEqual(
            line([0, 1], words, page), (0, "Новая строка", (8, 18, 212, 52))
        )
        self.assertIsNone(line([0, 1], words + [(20, 23, 60, 49, "")], page))
        self.assertIsNone(line([0, 1], words + [(10, 40, 210, 90, "")], page))
        self.assertIsNone(line([0, 1], words, dict(width=212, height=100)))
        self.assertIsNone(line([0, 1], [words[0], (120, 20, 210, 50, "???")], page))

    def test_round_robin_excludes_known_and_repeated_labels(self):
        def entry(i, label):
            return (0, i, label, (1, 2, 3, 4))

        candidates = [
            ("a", [entry(1, "KNOWN!"), entry(2, "ONE"), entry(3, "Two")]),
            ("b", [entry(1, "one"), entry(2, "THREE")]),
        ]
        with patch("scale_data.candidates", return_value=candidates):
            selected = select(None, 2, set(), {"known"})
        self.assertEqual(
            {k: v[0][1] for k, v in selected.items()}, {"a": "ONE", "b": "THREE"}
        )

    def test_reject_cross_split_component(self):
        directory = Path(__file__).resolve().parents[2] / ".local/hw-public-expanded"
        if not (directory / "calib.jsonl").exists():
            self.skipTest("optional public pilot cache missing")
        rows = [
            json.loads(s) for s in (directory / "calib.jsonl").read_text().splitlines()
        ]
        photos = {r["page"]: "fake" for r in rows}
        inspect_rows(rows, "calib", photos, directory)
        rows[-1]["component_ids"][1] = "different-formula"
        with self.assertRaises(ValueError):
            inspect_rows(rows, "calib", photos, directory)

    def test_reject_invalid_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            archive = base / "public.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("../invalid", b"data")
            for digest in ("bad", sha(archive)):
                with self.assertRaises(ValueError):
                    unpack(base, base / "out", {"archive_sha256": digest})


if __name__ == "__main__":
    unittest.main()
