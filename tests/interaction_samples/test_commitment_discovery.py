"""Real SQLite tests of evidence-based, non-executing discovery."""
import sqlite3
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "deepthought"))
from services.discord_commitments import CommitmentStore


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "ledger.sqlite3"
        self.store = CommitmentStore(self.path)

    def cmd(self, text, mid, **overrides):
        args = dict(channel_id="123", author_id="456", message_id=str(mid),
                    text="commitment: " + text, participation_reason="direct_message",
                    private_dm=True)
        args.update(overrides)
        return self.store.execute(**args)

    def prepare(self, task, state):
        self.cmd("add Example", task)
        if state == "unplanned":
            return
        self.cmd(f"plan {task} review", task + 1)
        if state == "planned":
            return
        if state == "verified":
            self.cmd(f"run {task} {task + 1}", task + 2)
        else:
            self.cmd(f"queue {task} {task + 1}", task + 2)
            if state == "failed":
                with sqlite3.connect(self.path) as db:
                    db.execute("UPDATE commitment_jobs SET state='failed',attempts=3 WHERE task_id=?",
                               (str(task),))

    def test_ranked_bounded_and_no_execution(self):
        self.prepare(10, "unplanned")
        self.prepare(20, "planned")
        self.prepare(30, "verified")
        self.prepare(40, "failed")
        self.prepare(50, "queued")
        result = self.cmd("opportunities", 100)
        self.assertLess(result.index("Commitment 40"), result.index("Commitment 30"))
        self.assertLess(result.index("Commitment 30"), result.index("Commitment 20"))
        self.assertNotIn("Commitment 10:", result)
        self.assertNotIn("Commitment 50:", result)
        with sqlite3.connect(self.path) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM commitment_jobs").fetchone()[0], 2)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM commitment_executions").fetchone()[0], 4)

    def test_private_scope_and_opt_in_scheduler(self):
        self.prepare(10, "planned")
        self.assertFalse(self.store.discover_once())
        self.assertIn("only in", self.cmd("discover on", 30, private_dm=False))
        self.assertIn("enabled", self.cmd("discover on", 31))
        now = time.time() + 1
        self.store = CommitmentStore(self.path)
        self.assertTrue(self.store.discover_once(now=now))
        self.assertFalse(self.store.discover_once(now=now + 1))
        self.assertIn("Commitment 10:", self.cmd("discoveries", 32))
        self.assertNotIn("Commitment 10:", self.cmd("discoveries", 33, author_id="777"))
        self.assertNotIn("Commitment 10:", self.cmd("opportunities", 34, channel_id="999"))
        self.assertIn("disabled", self.cmd("discover off", 35))
        self.assertFalse(self.store.discover_once(now=now + 10000))
        self.assertIn("No scheduled", self.cmd("discoveries", 36))
        self.assertIn("newer", self.cmd("discover on", 29))
        self.assertFalse(self.store.discover_once(now=now + 10001))

    def test_discovery_revalidates_and_dismisses_current_state(self):
        self.prepare(10, "planned")
        self.cmd("discover on", 30)
        self.store.discover_once(now=time.time() + 1)
        self.assertIn("Commitment 10:", self.cmd("discoveries", 31))
        self.assertIn("dismissed", self.cmd("dismiss 10", 32))
        self.assertNotIn("Commitment 10:", self.cmd("discoveries", 33))
        self.cmd("run 10 11", 34)
        self.assertIn("verified report", self.cmd("opportunities", 35))
        self.cmd("result 10", 36)
        self.assertNotIn("Commitment 10:", self.cmd("opportunities", 37))

    def test_stalled_and_invalid_evidence_have_distinct_priority(self):
        self.prepare(10, "queued")
        self.prepare(20, "verified")
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE commitment_jobs SET next_attempt_at=? WHERE task_id='10'",
                       (time.time() - 400,))
            db.execute("UPDATE commitment_executions SET evidence_json='{}' WHERE task_id='20'")
        result = self.cmd("opportunities", 30)
        self.assertIn("fails verification", result)
        self.assertIn("overdue", result)
        self.assertLess(result.index("Commitment 20"), result.index("Commitment 10"))
        self.cmd("cancel 10", 31)
        self.assertNotIn("Commitment 10:", self.cmd("opportunities", 32))

    def test_concurrent_scans_do_not_duplicate_due_work(self):
        self.prepare(10, "planned")
        self.cmd("discover on", 20)
        now = time.time() + 1
        with ThreadPoolExecutor(max_workers=4) as pool:
            scans = list(pool.map(lambda _: self.store.discover_once(now=now), range(8)))
        self.assertEqual(sum(scans), 1)
        self.assertTrue(self.store.discover_once(now=now + 900))


if __name__ == "__main__":
    unittest.main()
