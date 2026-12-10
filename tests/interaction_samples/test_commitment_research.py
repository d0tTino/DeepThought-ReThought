"""Public source validation, persisted provenance and explicit planning consent."""
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "deepthought"))
from services import commitment_research as r
from services import commitment_semantic_planning as p
from services.discord_commitments import CommitmentStore

STAMP = "2026-12-10T00:00:00Z"


def source(**changes):
    data = dict(full_name="Example/Project", private=False, visibility="public",
                default_branch="main", description="Public metadata", archived=False,
                pushed_at=STAMP, license={"spdx_id": "MIT"})
    data.update(changes)
    return json.dumps(data).encode()


class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = CommitmentStore(Path(self.tmp.name) / "db.sqlite")
        self.cmd("add Evaluate project", 10)

    def args(self, text, mid, **overrides):
        data = dict(channel_id="123", author_id="456", message_id=str(mid),
                    text="commitment: " + text, participation_reason="direct_message", private_dm=True)
        data.update(overrides)
        return data

    def cmd(self, text, mid, **overrides):
        return self.store.execute(**self.args(text, mid, **overrides))

    def begin(self, mid=20, text="research 10 Example/Project", **overrides):
        return self.store.begin_research(**self.args(text, mid, **overrides))

    def test_fixed_destination_and_explicit_scope(self):
        for invalid in ("https://example.com/a", "a/..", "a/b?token=x", "a/b/c", "a/%2e"):
            self.assertIsNone(r.parse_command("commitment: research 10 " + invalid))
        self.assertIsNone(self.begin(private_dm=False))
        self.assertIsNone(self.begin(author_id="999"))
        self.assertIsNone(self.begin(participation_reason="active_followup"))
        req = self.begin()
        self.assertEqual(req.url, "https://api.github.com/repos/example/project")
        self.assertIsNone(self.begin())

    def test_source_identity_and_public_visibility_required(self):
        for i, raw in enumerate((source(private=True), source(visibility="internal"),
                                 source(full_name="wrong/project"), b"{}", b"x" * 65537)):
            req = self.begin(20 + i)
            self.assertFalse(self.store.finish_research(req, raw, STAMP))
        self.assertIn("failed", self.cmd("evidence 10", 30))

    def test_snapshot_persists_and_is_scoped(self):
        req = self.begin()
        self.assertTrue(self.store.finish_research(req, source(), STAMP))
        self.store = CommitmentStore(self.store.path)
        report = self.cmd("evidence 10", 21)
        self.assertIn("Public metadata", report)
        self.assertIn("api.github.com/repos/example/project", report)
        self.assertNotIn("Public metadata", self.cmd("evidence 10", 22, author_id="999"))
        with sqlite3.connect(self.store.path) as db:
            db.execute("UPDATE commitment_research SET evidence_json='{}'")
        self.assertIn("integrity check", self.cmd("evidence 10", 23))

    def test_planner_uses_evidence_only_with_explicit_opt_in(self):
        self.assertIsNone(self.store.begin_proposal(**self.args("propose 10 evidence", 19)))
        self.assertTrue(p.wants_evidence("commitment: propose 10\tevidence"))
        self.assertTrue(self.store.finish_research(self.begin(), source(), STAMP))
        plain = self.store.begin_proposal(**self.args("propose 10", 21))
        self.assertIsNone(plain.evidence)
        grounded = self.store.begin_proposal(**self.args("propose 10 evidence", 22))
        self.assertIn("Public metadata", p.prompt(grounded))
        self.assertIn("public_source_snapshot", p.review_prompt(grounded, {"options": []}))
        self.assertNotIn("456", p.prompt(grounded))
        self.assertNotIn("Public metadata", p.prompt(plain))
        with sqlite3.connect(self.store.path) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM commitment_jobs").fetchone()[0], 0)

    def test_late_results_and_cancelled_commitments(self):
        old = self.begin()
        new = self.begin(21)
        self.assertFalse(self.store.finish_research(old, source(), STAMP))
        self.cmd("cancel 10", 22)
        self.assertFalse(self.store.finish_research(new, source(), STAMP))
        self.assertIn("obsolete", self.cmd("evidence 10", 23))


if __name__ == "__main__":
    unittest.main()
