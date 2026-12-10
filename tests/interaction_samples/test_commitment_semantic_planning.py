"""Semantic proposal boundaries with real SQLite and fake backend output."""
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "deepthought"))
from services import commitment_semantic_planning as p
from services.discord_commitments import CommitmentStore


def candidate():
    return {"options": [
        {"title": "Inventory first", "steps": ["List known assets"], "completion": ["Inventory reviewed"], "tradeoff": "More preparation"},
        {"title": "Prototype first", "steps": ["Build a small example"], "completion": ["Example evaluated"], "tradeoff": "Faster initial feedback"},
    ], "recommended": 1}


class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "db.sqlite"
        self.store = CommitmentStore(self.path)
        self.cmd("add Improve project", 10)

    def cmd(self, text, mid, **overrides):
        args = dict(channel_id="123", author_id="456", message_id=str(mid),
                    text="commitment: " + text, participation_reason="direct_message", private_dm=True)
        args.update(overrides)
        return self.store.execute(**args)

    def begin(self, mid=20, **overrides):
        args = dict(channel_id="123", author_id="456", message_id=str(mid),
                    text="commitment: propose 10", participation_reason="direct_message", private_dm=True)
        args.update(overrides)
        return self.store.begin_proposal(**args)

    def test_valid_advisory_proposal_and_backend_contract(self):
        request = self.begin()
        self.assertIsNotNone(request)
        self.assertIn("Improve project", p.prompt(request))
        self.assertNotIn("456", p.prompt(request))
        raw = json.dumps(candidate())
        self.assertEqual(p.extract_response(json.dumps({"candidates":[{"text":raw}]}).encode()), raw)
        self.assertTrue(self.store.finish_proposal(request, raw))
        response = self.cmd("proposal 10", 21)
        self.assertIn("Prototype first (model recommendation)", response)
        self.assertIn("not executed or authorized", response)
        with sqlite3.connect(self.path) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM commitment_executions").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM commitment_jobs").fetchone()[0], 0)

    def test_malformed_model_output_cannot_create_authority(self):
        for i, bad in enumerate([
            {"options": candidate()["options"], "recommended": True},
            dict(candidate(), tool="shell"),
            dict(candidate(), options=[candidate()["options"][0]] * 2),
            dict(candidate(), recommended=5),
        ]):
            request = self.begin(20+i)
            self.assertFalse(self.store.finish_proposal(request, json.dumps(bad)))
        self.assertIn("failed", self.cmd("proposal 10", 30))
        with self.assertRaises(ValueError):
            p.validate('{"options":[],"recommended":0,"recommended":1}')

    def test_scope_and_explicit_private_authorization(self):
        self.assertIsNone(self.begin(private_dm=False))
        self.assertIsNone(self.begin(author_id="777"))
        self.assertIsNone(self.begin(channel_id="999"))
        self.assertIsNone(self.begin(participation_reason="active_followup"))
        self.assertIsNone(self.begin(9))
        request = self.begin()
        self.assertTrue(self.store.finish_proposal(request, json.dumps(candidate())))
        self.assertNotIn("Inventory", self.cmd("proposal 10", 21, author_id="777"))

    def test_late_results_and_closed_commitments(self):
        old = self.begin(20)
        self.assertIsNone(self.begin(20))
        new = self.begin(22)
        self.assertFalse(self.store.finish_proposal(old, json.dumps(candidate())))
        self.assertTrue(self.store.finish_proposal(new, json.dumps(candidate())))
        third = self.begin(23)
        self.cmd("cancel 10", 24)
        self.assertFalse(self.store.finish_proposal(third, json.dumps(candidate())))
        self.assertIn("closed", self.cmd("proposal 10", 25))

    def test_formatted_output_respects_discord_message_budget(self):
        bad = candidate()
        for index, option in enumerate(bad["options"]):
            option["title"] = str(index) + "*" * 99
            option["steps"] = [str(index) + "*" * 99] * 3
            option["completion"] = ["*" * 100] * 2
            option["tradeoff"] = "*" * 100
        with self.assertRaisesRegex(ValueError, "message length"):
            p.validate(json.dumps(bad))

    def test_restart_pending_and_new_request_recovery(self):
        self.begin()
        self.store = CommitmentStore(self.path)
        self.assertIn("pending", self.cmd("proposal 10", 21))
        request = self.begin(22)
        self.assertTrue(self.store.finish_proposal(request, json.dumps(candidate())))
        self.assertIn("Inventory first", self.cmd("proposal 10", 23))


    def test_critic_is_blind_to_original_recommendation_and_runs_once(self):
        import asyncio
        draft = candidate()
        raw = json.dumps(draft)
        review = self.review()
        calls = []
        async def generate(prompt):
            calls.append(prompt)
            return raw if len(calls) == 1 else json.dumps(review)
        request = self.begin()
        first, second = asyncio.run(p.generate_reviewed(request, generate))
        self.assertEqual(len(calls), 2)
        material = json.loads(calls[1].split("Material JSON: ", 1)[1])
        self.assertEqual(set(material), {"objective", "options"})
        self.assertTrue(self.store.finish_proposal(request, first, second))
        self.assertIn("Critic-reviewed", self.cmd("proposal 10", 21))
        self.assertIn("Assumption:", self.cmd("critique 10", 22))

    @staticmethod
    def review():
        return {"verdict": "retain", "critiques": [
            {"assumption": "Assets are accessible", "failure": "Missing inventory", "check": "Compare source list"},
            {"assumption": "A prototype is feasible", "failure": "Scope is too large", "check": "Test smallest example"},
        ], "revised": None, "question": None}

    def test_revision_and_clarification_have_distinct_results(self):
        revised = candidate()
        revised["options"][0]["steps"] = ["Verify access before listing assets"]
        review = dict(self.review(), verdict="revise", revised=revised)
        self.assertTrue(self.store.finish_proposal(self.begin(), json.dumps(candidate()), json.dumps(review)))
        self.assertIn("Verify access", self.cmd("proposal 10", 21))
        self.assertIn("Critic-revised", self.cmd("proposal 10", 22))
        review = dict(self.review(), verdict="clarify", question="Which assets are accessible?")
        self.assertTrue(self.store.finish_proposal(self.begin(23), json.dumps(candidate()), json.dumps(review)))
        result = self.cmd("proposal 10", 24)
        self.assertIn("no approach recommended", result)
        self.assertIn("Which assets", result)
        self.assertNotIn("model recommendation", result)
        with sqlite3.connect(self.path) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM commitment_jobs").fetchone()[0], 0)

    def test_bad_critic_output_never_counts_as_review(self):
        import asyncio
        request = self.begin()
        calls = []
        async def generate(prompt):
            calls.append(prompt)
            return json.dumps(candidate()) if len(calls) == 1 else '{"verdict":"retain","tool":"shell"}'
        raw, critique = asyncio.run(p.generate_reviewed(request, generate))
        self.assertIsNone(critique)
        self.assertTrue(self.store.finish_proposal(request, raw, critique))
        self.assertIn("Unreviewed", self.cmd("proposal 10", 21))
        self.assertIn("No valid critique", self.cmd("critique 10", 22))
        with self.assertRaises(ValueError):
            p.validate_review(json.dumps(dict(self.review(), verdict="revise", revised=candidate())), candidate())

    def test_invalid_draft_never_reaches_critic(self):
        import asyncio
        calls = []
        async def generate(prompt):
            calls.append(prompt)
            return "{}"
        request = self.begin()
        self.assertEqual(asyncio.run(p.generate_reviewed(request, generate)), (None, None))
        self.assertEqual(len(calls), 1)

    def test_review_is_scoped_and_late_result_cannot_replace_it(self):
        raw, review = json.dumps(candidate()), json.dumps(self.review())
        old = self.begin()
        new = self.begin(22)
        self.assertFalse(self.store.finish_proposal(old, raw, review))
        self.assertTrue(self.store.finish_proposal(new, raw, review))
        self.assertIn("Model critique", self.cmd("critique 10", 23))
        self.assertNotIn("Assets are accessible", self.cmd("critique 10", 24, author_id="777"))
        self.begin(25)
        self.assertIn("No valid critique", self.cmd("critique 10", 26))
        self.cmd("cancel 10", 27)
        self.assertIn("No current critique", self.cmd("critique 10", 28))


if __name__ == "__main__":
    unittest.main()
