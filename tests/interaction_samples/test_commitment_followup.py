"""Iterative evidence revision using real persistence and synthetic API/model output."""
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "deepthought"))
from services import commitment_followup as f
from services import commitment_investigation as i
from services.discord_commitments import CommitmentStore
from test_commitment_investigation import COMMAND, file_response, assessment, SHA


def revised(**changes):
    data = dict(verdict="contradicted", findings=[
        {"source": 2, "line": 1, "quote": "answer = 8", "interpretation": "The additional file overrides the value."}],
        change_reason="New source suggests a different value.", unknown="Runtime behavior remains untested.")
    data.update(changes)
    return json.dumps(data)


class FollowupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = CommitmentStore(Path(self.tmp.name)/"db.sqlite")
        self.cmd("add Check project", 10)
        root = self.store.begin_investigation(**self.args(COMMAND, 20))
        self.assertEqual(self.store.finish_investigation(root, file_response(), assessment()), "ready")

    def args(self, text, mid, **overrides):
        args = dict(channel_id="123", author_id="456", message_id=str(mid),
                    text="commitment: "+text, participation_reason="direct_message", private_dm=True)
        args.update(overrides)
        return args

    def cmd(self, text, mid, **overrides):
        return self.store.execute(**self.args(text, mid, **overrides))

    def begin(self, mid=21, path="src/config.py", **overrides):
        return self.store.begin_followup(**self.args("followup 10 "+path, mid, **overrides))

    def finish(self, req, analysis=None):
        return self.store.finish_followup(req, file_response(b"answer = 8\n", path=req.request.path), analysis)

    def test_revision_retains_original_and_sources(self):
        req = self.begin()
        self.assertEqual(req.request.revision, SHA)
        self.assertEqual(req.previous, "supported")
        self.assertEqual(self.finish(req, revised()), "ready")
        self.store = CommitmentStore(self.store.path)
        self.assertIn("supported → contradicted", self.cmd("followups 10", 22))
        self.assertIn("S2 L1:", self.cmd("followups 10 1", 23))
        self.assertIn("supported", self.cmd("investigation 10", 24))
        self.assertNotIn("answer = 8", self.cmd("followups 10", 25, author_id="999"))

    def test_changed_or_definite_verdict_requires_new_citation(self):
        req = self.begin()
        sources = [*req.sources, i.extract(req.request, file_response(b"answer = 8\n", path=req.request.path))]
        with self.assertRaises(ValueError):
            f.validate(revised(findings=[{"source":1,"line":2,"quote":"    return 7","interpretation":"Old evidence"}]), sources, req.previous)
        with self.assertRaises(ValueError):
            f.validate(revised(findings=[{"source":2,"line":1,"quote":"answer = 9","interpretation":"Fabricated"}]), sources, req.previous)
        with self.assertRaises(ValueError):
            f.validate(revised(verdict="inconclusive",findings=[]), sources, req.previous)
        self.assertEqual(self.finish(req, revised(findings=[])), "evidence_only")
        self.assertIn("no valid revised verdict", self.cmd("followups 10", 22))

    def test_bounds_and_scope(self):
        self.assertIsNone(self.begin(path="src/example.py"))
        self.assertIsNone(self.begin(path="../secret"))
        self.assertIsNone(self.begin(private_dm=False))
        self.assertIsNone(self.begin(author_id="999"))
        first = self.begin()
        self.assertEqual(self.finish(first, revised()), "ready")
        self.assertIsNone(self.begin(22))
        second = self.begin(23, "src/runtime.py")
        self.assertEqual(second.previous, "contradicted")
        self.assertEqual(len(second.sources), 2)
        self.assertEqual(self.finish(second, revised(findings=[{"source":3,"line":1,"quote":"answer = 8","interpretation":"Third source"}])), "ready")
        self.assertIsNone(self.begin(24, "src/other.py"))
        self.assertIn("supported → contradicted", self.cmd("followups 10 1", 25))
        self.assertIn("contradicted → contradicted", self.cmd("followups 10 2", 26))

    def test_stale_or_closed_requests(self):
        old, new = self.begin(), self.begin(22)
        self.assertEqual(self.finish(old, revised()), "obsolete")
        self.cmd("cancel 10", 23)
        self.assertEqual(self.finish(new, revised()), "obsolete")

    def test_corruption_and_new_root(self):
        req = self.begin()
        self.finish(req, revised())
        with sqlite3.connect(self.store.path) as db:
            db.execute("UPDATE commitment_followups SET evidence_json='{}'")
        self.assertIn("failed integrity", self.cmd("followups 10", 22))
        self.assertIsNone(self.begin(23, "src/new.py"))
        root = self.store.begin_investigation(**self.args(COMMAND, 24))
        self.store.finish_investigation(root, file_response(), assessment())
        self.assertIn("No follow-up", self.cmd("followups 10", 25))


if __name__ == "__main__":
    unittest.main()
