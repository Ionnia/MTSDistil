"""Fixture-based timing audit of one-shot and resumed runs, independent of CUDA."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import audit_scale_train as audit


class SessionTiming(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.current = root / "current"
        self.old = root / "previous"
        self.enterContext(patch.object(audit, "ROOT", self.current))
        self.enterContext(patch.object(audit, "DEST", self.current / audit.BRANCH))
        self.trace = [dict(step=i, seconds=2) for i in range(1, 751)]
        for folder in (self.current, self.old):
            branch = folder / audit.BRANCH
            branch.mkdir(parents=True)
            (folder / "provenance.json").write_text('{"data":1}')
            (branch / "replicas-500.json").write_text('["abc","abc"]')
            (branch / "dev-500.json").write_text('{"exact":1}')
        (self.old / audit.BRANCH / "steps.json").write_text(
            json.dumps(self.trace[:500])
        )
        (self.old / "status.json").write_text(
            json.dumps(
                dict(
                    start=0, end=1200, devices=["T4", "T4"], exit_code=1, resumable=True
                )
            )
        )
        self.final = dict(
            start=1400, end=2050, devices=["T4", "T4"], exit_code=0, resumable=True
        )

    def test_continuous(self):
        status = {**self.final, "start": 0}
        self.assertEqual(
            audit.check_sessions(self.trace, 2, status, [])["worker_s"], 2050
        )
        with self.assertRaises(ValueError):
            audit.check_sessions(self.trace, 2, self.final, [])

    def test_resumed(self):
        prior = [(500, self.old)]
        result = audit.check_sessions(self.trace, 2, self.final, prior)
        self.assertEqual(
            result, dict(worker_s=1850, session_seconds=[1200, 650], resume_steps=[500])
        )
        with self.assertRaises(ValueError):
            audit.check_sessions(self.trace, 2, {**self.final, "end": 1899}, prior)
        self.trace[0]["seconds"] = 3
        with self.assertRaises(ValueError):
            audit.check_sessions(self.trace, 2, self.final, prior)


if __name__ == "__main__":
    unittest.main()
