"""Boundary cases for the prespecified diagnostics and units of resampling."""
import unittest

from score_scale import diagnose, deltas
from sensitivity import summarize


class TestScale(unittest.TestCase):
    def test_math(self):
        ref = "$a+b$"
        for answer, category in [
            ("$a+b$", "exact"), ("$a + b$", "sign_spacing_only"),
            ("", "delimiters"), ("$$a+b$$", "delimiters"), ("a+b", "delimiters"),
            ("$a+}{b$", "braces"), ("$a+{b$", "braces"), ("$a-b$", "other"),
            (r"$a+\{b\}$", "controls"), (r"$a+\$b$", "controls"),
            (r"$a+\beta$", "controls"), (r"$a+\mathrm{b}$", "controls"),
        ]:
            self.assertEqual(diagnose(ref, answer), category)
        self.assertEqual(diagnose(r"$A\cup B$", r"$A\cupB$"), "controls")
        self.assertEqual(diagnose(r"$\frac{a}{b}$", r"$\frac{a}{c}$"), "other")
        self.assertEqual(diagnose(r"$\text{a + b}$", r"$\text{a+b}$"), "other")

    def test_pairs(self):
        def row(ref, answer):
            return dict(page="p", reference=ref, markdown=answer)

        pairs = [(row("ab", ""), row("ab", "ab")), (row("cd", "cd"), row("cd", "c"))]
        report = deltas(pairs, True)
        self.assertEqual(report["units"], 1)
        self.assertEqual(report["cer_delta_pp_ci95"], [-25.0, -25.0])
        self.assertEqual(report["exact_delta_pp_ci95"], [0.0, 0.0])
        self.assertEqual((report["became_exact"], report["lost_exact"]), (1, 1))

    def test_photo_sensitivity(self):
        rows = [dict(page="A", chars=3, old=2, new=1),
                dict(page="A", chars=7, old=1, new=2),
                dict(page="B", chars=10, old=4, new=2)]
        report, pages = summarize(rows, False)
        self.assertEqual((report["n"], report["pages"], report["chars"]), (3, 2, 20))
        self.assertEqual(report["lines_change"], dict(better=2, same=0, worse=1))
        self.assertEqual(report["pages_change"], dict(better=1, same=1, worse=0))
        self.assertEqual((report["old_exact"], report["new_exact"], report["delta_pp"]), (0, 0, -10))
        self.assertEqual([r["chars"] for r in pages], [10, 10])


if __name__ == "__main__":
    unittest.main()
