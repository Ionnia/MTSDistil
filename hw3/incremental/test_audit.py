"""Regression checks for the 200 ms cutoff. No model, images or logged runs required."""
import unittest

from audit import measure, timing


def event(rev, t, text, piece=None, done=False):
    return dict(rev=rev, at_ms=1000+t, piece=piece if piece is not None else text, text=text, done=done)


def evaluate(ui, finish="stop"):
    job = dict(start_ms=1010, end_ms=1200, finish_reason=finish, generated=3, cancelled=False,
               raw="$x$", markdown="$x$")
    row = dict(id="example", frames=[dict(arrive_ms=0), dict(arrive_ms=1000)], jobs=[job], ui=ui)
    return measure(row, "$x$")


class AuditTest(unittest.TestCase):
    def test_old_complete_answer_is_only_a_preview(self):
        r = evaluate([event(1, -10, "$x$", done=True), event(2, 210, "$x$", done=True)])
        self.assertEqual((r["preview"], r["correct"]), ("$x$", "$x$"))
        self.assertEqual((r["first_ms"], r["final_ms"]), (210, 210))

    def test_grey_suffix_and_one_frame_rewrite(self):
        r = evaluate([event(1, -10, "$x$"), event(2, 200, "$x$", piece="$"),
                      event(2, 220, "$y"), event(2, 240, "$x$", done=True)])
        self.assertEqual((r["first_ms"], r["content_ms"], r["final_ms"]), (200, 220, 240))
        self.assertEqual(r["correct"], "$")
        self.assertTrue(r["revised_after_deadline"])

    def test_truncated_or_unshown(self):
        for ui, reason in (([event(2, 200, "$x$", done=True)], "length"),
                           ([event(2, 200, "$x$")], "stop")):
            self.assertIsNone(evaluate(ui, reason)["final_ms"])

    def test_p95_is_not_a_maximum_at_n24(self):
        result = timing([200] * 23 + [200.00001])
        self.assertTrue(result["p95_pass"])
        self.assertEqual(result["within_200"], 23)
        self.assertFalse(result["all_pass"])
        self.assertFalse(timing([200] * 17 + [None])["p95_pass"])


if __name__ == "__main__":
    unittest.main()
