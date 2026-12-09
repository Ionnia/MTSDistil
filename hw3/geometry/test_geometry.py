"""Checks use the original dev logs and in-memory examples, without a server."""
import gzip
import json
import unittest
from unittest.mock import patch

import measure_dev as measure
from report_dev import summarize


class GeometryTest(unittest.TestCase):
    def test_boundary_and_tie(self):
        self.assertEqual(measure.canvas((450, 100), "hybrid"), (1260, 140))
        self.assertEqual(measure.canvas((451, 100), "hybrid"), (840, 168))
        # At 9:1 the 36x5 and 45x4 scales tie. The earlier grid wins.
        self.assertEqual(measure.canvas((1260, 140), "hybrid"), (1008, 140))
        for ratio in range(1, 400):
            size = (ratio, 10)
            for mode in (180, 225, "hybrid"):
                w, h = measure.canvas(size, mode)
                self.assertEqual((w % 28, h % 28), (0, 0))
                self.assertEqual(w*h, 784*measure.selected(size, mode))

    def test_extra_blocks(self):
        rows = [dict(id=f"{g}-{i}", group=g, split="dev-extra") for g in ("mixed", "formula", "text")
                for i in range(128)]
        with patch.object(measure, "lines", return_value=rows), patch.object(measure, "file_hash"):
            first = measure.extra_manifest()["blocks"]
            self.assertEqual(first, measure.extra_manifest()["blocks"])
        for i, block in enumerate(first.values()):
            self.assertCountEqual(block["images"], [r["id"] for r in rows[i::4]])
        self.assertEqual([mode for _, mode in measure.EXTRA_ORDER],
                         [225, "hybrid", "hybrid", 225, "hybrid", 225, 225, "hybrid"])

    def test_reject_changed_evidence(self):
        raw = gzip.decompress((measure.HERE / "dev/evidence.json.gz").read_bytes())
        for field in ("cache", "size", "log", "swap"):
            with self.subTest(field=field):
                runs = json.loads(raw)
                run = runs[0]
                row = run["rows"][1]
                if field == "cache":
                    row["usage"]["prompt_tokens_details"]["cached_tokens"] = 0
                if field == "size":
                    row["size"][0] += 28
                if field == "log":
                    run["log"] = run["log"].replace("n_tokens_batch = 225", "n_tokens_batch = 180", 1)
                if field == "swap":
                    run["memory"][-1]["swapout_pages"] += 1
                with self.assertRaises(ValueError):
                    summarize(runs, None)


if __name__ == "__main__":
    unittest.main()
