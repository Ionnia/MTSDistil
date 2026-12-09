"""Small deterministic checks of page weighting, thresholds, and the sensitivity split."""
import unittest

from paired import design
from score import summarize


def sample(page, chars, before, after):
    return dict(page=page, chars=chars, base=before, ce=after, base_raw=before, ce_raw=after)


class RussianScores(unittest.TestCase):
    def test_page_bootstrap(self):
        # One page has 16 reference characters, the other only four.
        rows = [sample("A", 10, 8, 1), sample("A", 6, 1, 2), sample("B", 4, 0, 0)]
        result, pages = summarize(rows, .2)
        self.assertEqual(result["ce"]["cer"], .15)
        self.assertTrue(result["ce_meets_15_percent"])
        self.assertEqual(result["ce"]["cer_ci95"], [0., 3/16])
        self.assertEqual(result["delta_pp_ci95"], [-37.5, 0.])
        self.assertEqual(result["lines_change"]["better_fraction"], 1/3)
        self.assertEqual(result["pages_change"]["better_fraction"], .5)
        self.assertEqual([r["ce_exact"] for r in pages], [0, 1])
        self.assertAlmostEqual(result["ce_minus_previous_pp"], -5)
        result, _ = summarize(rows[:2], .2)
        self.assertFalse(result["ce_meets_15_percent"])

    def test_frozen_images(self):
        rows, _, _, images, _ = design()
        self.assertEqual([len(keys) for keys in images.values()], [213, 213])
        self.assertEqual(sum(len(r["reference"]) for r in rows), 13666)
        self.assertEqual(sum(len(r["reference"]) for r in rows if r["novel"]), 13498)
        self.assertEqual(sum(bool(r["foreign_categories"]) for r in rows), 199)


if __name__ == "__main__":
    unittest.main()
