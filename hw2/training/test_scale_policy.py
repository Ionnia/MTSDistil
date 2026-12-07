"""Small deterministic tests of the 12k selection and sharding, without model weights."""

from copy import deepcopy
import unittest

from scale_policy import CHECKS, GROUPS, WEIGHTS, plan, rate, select, summarize


class PolicyTests(unittest.TestCase):
    def test_schedule_and_sharding(self):
        rows = [dict(id=f"{g}-{i}", group=g) for g in GROUPS for i in range(4000)]
        batches = plan(rows)
        self.assertEqual(batches, plan(rows))
        self.assertEqual(len(batches), 750)
        self.assertCountEqual(
            [r["id"] for b in batches for r in b], [r["id"] for r in rows]
        )
        for b in batches:
            denom = sum(WEIGHTS[r["group"]] for r in b)
            parts = [
                sum(WEIGHTS[r["group"]] for r in b[i::2]) / denom for i in range(2)
            ]
            self.assertAlmostEqual(sum(parts), 1)
        self.assertAlmostEqual(rate(30), 6e-5)
        self.assertAlmostEqual(rate(750), 1e-5)
        with self.assertRaises(ValueError):
            plan(rows[:-1] + rows[-2:-1])

    def test_accept_guard_and_fallback(self):
        scores = summarize(
            [
                dict(group=g, edits=i % 2, raw_edits=1, chars=10)
                for g in GROUPS
                for i in range(152)
            ]
        )
        self.assertEqual(scores["formula"]["exact"], 76)
        dev = {step: deepcopy(scores) for step in CHECKS}
        self.assertTrue(select(dev)["diagnostic_only"])
        dev[250]["formula"]["exact"] += 10
        dev[250]["mixed"]["cer"] += 0.011
        self.assertTrue(select(dev)["diagnostic_only"])
        dev[500]["formula"]["exact"] += 1
        dev[750]["formula"]["exact"] += 1
        self.assertEqual(select(dev)["winner"]["step"], 500)
        dev[750]["formula"]["cer"] -= 0.001
        self.assertEqual(select(dev)["winner"]["step"], 750)
        self.assertTrue(select(dev)["dev_accepted"])
        dev[0]["mixed"]["n"] = 24
        with self.assertRaises(ValueError):
            select(dev)


if __name__ == "__main__":
    unittest.main()
