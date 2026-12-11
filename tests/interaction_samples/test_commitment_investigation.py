"""Commit-pinned file investigation: exact citations and lifecycle boundaries."""
import base64
import hashlib
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "deepthought"))
from services import commitment_investigation as i
from services.discord_commitments import CommitmentStore

SHA = "a" * 40
COMMAND = f"investigate 10 Example/Project {SHA} src/example.py | Does this return 7?"


def file_response(content=b"def answer():\n    return 7\n", **changes):
    data = dict(type="file", path="src/example.py", encoding="base64", size=len(content),
                content=base64.b64encode(content).decode(),
                sha=hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest())
    data.update(changes)
    return json.dumps(data).encode()


def assessment(**changes):
    data = dict(verdict="supported", findings=[
        {"line": 2, "quote": "    return 7", "interpretation": "The function returns 7."}],
        unknown="Callers and runtime behavior are not inspected.")
    data.update(changes)
    return json.dumps(data)


class InvestigationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = CommitmentStore(Path(self.tmp.name) / "db.sqlite")
        self.cmd("add Check project", 10)

    def args(self, text, mid, **overrides):
        data = dict(channel_id="123", author_id="456", message_id=str(mid),
                    text="commitment: " + text, participation_reason="direct_message", private_dm=True)
        data.update(overrides)
        return data

    def cmd(self, text, mid, **overrides):
        return self.store.execute(**self.args(text, mid, **overrides))

    def begin(self, mid=20, **overrides):
        return self.store.begin_investigation(**self.args(COMMAND, mid, **overrides))

    def test_fixed_target_and_exact_commit(self):
        req = self.begin()
        self.assertEqual(req.url, f"https://api.github.com/repos/example/project/contents/src/example.py?ref={SHA}")
        for invalid in ("../secret", "/secret", "a//b", "a?ref=main", "%2e"):
            self.assertIsNone(i.parse("commitment: " + COMMAND.replace("src/example.py", invalid)))
        self.assertIsNone(i.parse("commitment: " + COMMAND.replace(SHA, "main")))
        self.assertIsNone(self.begin())
        self.assertIsNone(self.begin(21, private_dm=False))
        self.assertIsNone(self.begin(21, author_id="777"))

    def test_git_blob_validation_and_bounded_source(self):
        req = self.begin()
        snapshot = i.extract(req, file_response())
        self.assertEqual(snapshot["lines"][1], "    return 7")
        for raw in (file_response(sha="bad"), file_response(type="symlink"),
                    file_response(path="different.py"), file_response(b"x"*12001),
                    file_response(b"x\n"*201), file_response(b"\x00")):
            with self.assertRaises(ValueError):
                i.extract(req, raw)

    def test_exact_quote_and_uncertainty_contract(self):
        snap = i.extract(self.begin(), file_response())
        self.assertEqual(i.validate(assessment(), snap)["verdict"], "supported")
        for raw in (assessment(findings=[]), assessment(findings=[
            {"line":2,"quote":"return 7","interpretation":"Wrong quote"}]),
            assessment(findings=[{"line":True,"quote":"def answer():","interpretation":"Wrong type"}])):
            with self.assertRaises(ValueError):
                i.validate(raw, snap)
        self.assertEqual(i.validate(assessment(verdict="inconclusive", findings=[]), snap)["verdict"], "inconclusive")

    def test_persisted_result_and_scope(self):
        req = self.begin()
        self.assertEqual(self.store.finish_investigation(req, file_response(), assessment()), "ready")
        self.store = CommitmentStore(self.store.path)
        result = self.cmd("investigation 10", 21)
        self.assertIn("L2:", result)
        self.assertIn(SHA, result)
        self.assertIn("not independently verified", result)
        self.assertNotIn("return 7", self.cmd("investigation 10", 22, author_id="999"))
        with sqlite3.connect(self.store.path) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM commitment_jobs").fetchone()[0], 0)
            db.execute("UPDATE commitment_investigations SET snapshot_json='{}'")
        self.assertIn("failed integrity", self.cmd("investigation 10", 23))

    def test_invalid_analysis_retains_evidence_not_conclusion(self):
        req = self.begin()
        self.assertEqual(self.store.finish_investigation(req, file_response(), assessment(findings=[])), "evidence_only")
        self.assertIn("no valid citation-checked", self.cmd("investigation 10", 21))
        self.assertNotIn("supported", self.cmd("investigation 10", 22))

    def test_stale_and_closed_requests_cannot_commit(self):
        old, new = self.begin(), self.begin(21)
        self.assertEqual(self.store.finish_investigation(old, file_response(), assessment()), "obsolete")
        self.cmd("cancel 10", 22)
        self.assertEqual(self.store.finish_investigation(new, file_response(), assessment()), "obsolete")
        self.assertIn("obsolete", self.cmd("investigation 10", 23))


if __name__ == "__main__":
    unittest.main()
