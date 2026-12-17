"""Offline controller tests with a frozen synthetic snapshot and scripted model replies."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from echoinsight.analytics import analyze_run, digest


def snapshot(folder, *, revision="revision", scope="plant"):
    docs = ["Recovered material in spring was 15 kg.", "Recovered material in winter was 8 kg.",
            "Recovered material excludes liquid waste."]
    records = [dict(id=f"r{i}", text=text, doc_id="source", page=i, revision="revision",
                    kind="text", method="native") for i, text in enumerate(docs, 1)]
    features = [dict(id="f", name="material_recovery", definition_version="v",
                     description="Mass recovered", exclude="Liquid", support=[r["id"] for r in records])]
    span = "Recovered material"
    decisions = [dict(record_id=r["id"], revision=revision, feature_id="f", definition_version="v",
                      relevant=True, start=0, end=len(span), evidence_span=span) for r in records]
    facts = [dict(id=f"a{i}", record_id=f"r{i}", evidence_ids=[f"r{i}"], value=value, entity="A",
                  unit="kg", metric="recovered", status="observed", precision="1", doc_id="source",
                  scope="plant" if i == 1 else scope, period=period)
             for i, (value, period) in enumerate([("15", "spring"), ("8", "winter")], 1)]
    hashes = {}
    for key, data in dict(records=records, facts=facts, catalog=features, decisions=decisions,
                          blocks=records, exceptions=[], pages=[], candidates=[], sample_map=[], gaps=[]).items():
        filename = key + (".json" if key == "catalog" else ".jsonl")
        content = json.dumps(data) if key == "catalog" else "".join(json.dumps(x) + "\n" for x in data)
        encoded = content.encode()
        (folder / filename).write_bytes(encoded)
        hashes[filename] = hashlib.sha256(encoded).hexdigest()
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps(dict(status="frozen", doc_id="source", snapshot_id=digest(hashes),
                                        catalog_digest=digest(features), sha256=hashes)))
    return manifest


class Replies:
    """Only replace inference. Production code selects, computes, checks and binds the result."""

    def __init__(self):
        self.plan = dict(question="How much did recorded recovery change from winter to spring?",
                         decision="Check whether to adjust processing capacity.",
                         countercheck="Confirm the measurement boundary.", intent="comparative",
                         feature_ids=["f"], evidence_ids=["r1"], fact_ids=["a1", "a2"],
                         tool="difference", feasibility="EXECUTABLE", missing="", parent=0)
        self.questions = [self.plan]
        self.criteria = dict(additional=["limitations"], unexpressed=[])
        self.claims = iter(["The reported increase was {{v1}} kg."])
        self.verdicts = iter(["PASS"])
        self.repairs = iter(["stop"])
        self.calls = []

    def generate(self, stage, instruction, payload):
        self.calls.append(stage)
        if stage == "analytics.plan":
            return {"questions": self.questions}
        if stage == "analytics.criteria":
            return self.criteria
        if stage == "analytics.draft":
            return dict(result_id=payload["result_id"], title="Recovered material", claim=next(self.claims),
                        next_step="Check the measurement boundary.", view="bars")
        if stage == "analytics.judge":
            verdict = next(self.verdicts)
            checks = [dict(criterion_id=k, claim_id=payload["claim_id"], verdict="PASS",
                           evidence_ids=list(payload["sources"]), reason_code="supported", gap="")
                      for k in payload["rubrics"]]
            if verdict == "FAIL":
                checks[0].update(verdict="FAIL", reason_code="overstatement", gap="Check the wording.")
            elif verdict == "stale":
                checks[0]["claim_id"] = "another-claim"
            elif verdict == "omitted":
                checks.pop()
            elif verdict == "duplicate":
                checks.append(checks[0])
            elif verdict == "foreign":
                checks[0]["evidence_ids"] = ["foreign"]
            return {"verdicts": checks}
        if stage == "analytics.refine":
            action = next(self.repairs)
            return dict(action=action, target=payload["gaps"][0]["name"],
                        record_id="r3" if action == "add_evidence" else "")
        raise AssertionError(stage)


class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = Replies()
        self.events = []

    def analyze(self, **kwargs):
        return analyze_run(snapshot(self.root, **kwargs), model=self.model,
                           emit=lambda event, **fields: self.events.append((event, fields)))

    def test_source_to_display_and_frozen_criteria(self):
        self.model.plan["intent"] = "descriptive"
        result = self.analyze()
        card, = result["findings"]
        contract, = result["criteria"]
        self.assertEqual(card["state"], "SUPPORTED")
        self.assertEqual(card["rows"][0]["value"], "7")
        self.assertEqual(card["claim"], "The reported increase was 7 kg.")
        self.assertEqual(card["evidence_ids"], ["r1", "r2"])
        self.assertEqual(card["contract_hash"], contract["sha256"])
        self.assertEqual(set(contract["semantic"]), {"answer_fit", "comparability", "entailment", "limitations"})
        self.assertEqual(self.model.calls, ["analytics.plan", "analytics.criteria", "analytics.draft",
                                            "analytics.judge"])
        self.assertEqual(self.events[-1][0], "analytics.final")

    def test_stale_decisions_block_planning(self):
        with self.assertRaisesRegex(ValueError, "stale"):
            self.analyze(revision="old")
        self.assertFalse(self.model.calls)

    def test_changed_facts_cannot_be_used_with_an_older_manifest(self):
        path = snapshot(self.root)
        (self.root / "facts.jsonl").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Snapshot mismatch"):
            analyze_run(path, model=self.model, emit=lambda *a, **k: None)
        self.assertFalse(self.model.calls)

    def test_narrower_question_keeps_original_unresolved(self):
        parent = dict(self.model.plan, question="Did a new process cause the change?",
                      feasibility="PARTIAL", missing="No intervention data")
        self.model.questions = [parent, dict(self.model.plan, parent=1)]
        result = self.analyze()
        original, narrowed = result["findings"]
        self.assertEqual(original["state"], "UNRESOLVED")
        self.assertEqual(narrowed["state"], "SUPPORTED")
        self.assertEqual(narrowed["parent_id"], original["id"])
        self.assertEqual(result["review_queue"][-1]["question_id"], original["id"])
        self.assertEqual(self.model.calls.count("analytics.criteria"), 1)

    def test_invalid_plans_never_reach_solver(self):
        self.model.questions = [dict(self.model.plan, **v) for v in
            [dict(tool="run_code"), dict(tolerance=1), dict(fact_ids=[]),
             dict(fact_ids=["a1", "a1"]), dict(evidence_ids=["foreign"])]]
        result = self.analyze()
        self.assertTrue(all(p["rejection"] for p in result["proposals"]))
        self.assertFalse(result["findings"])
        self.assertEqual(self.model.calls, ["analytics.plan"])

    def test_hard_failures_cannot_be_approved_by_the_model(self):
        card, = self.analyze(scope="other")["findings"]
        self.assertEqual(card["reason"], "incompatible_scope")
        self.assertEqual(card["state"], "UNRESOLVED")
        self.assertNotIn("analytics.draft", self.model.calls)

    def test_reject_uncompiled_criteria(self):
        for change in [dict(additional=["custom_python"]), dict(pass_flag=True),
                       dict(unexpressed=["No comparison population"])]:
            with self.subTest(change=change):
                self.model = Replies()
                self.model.criteria.update(change)
                card, = self.analyze()["findings"]
                self.assertEqual(card["state"], "UNRESOLVED")
                self.assertNotIn("analytics.judge", self.model.calls)

    def test_literal_values_are_held_before_judging(self):
        self.model.claims = iter(["Recovery rose by 90 kg."])
        card, = self.analyze()["findings"]
        self.assertEqual(card["state"], "UNRESOLVED")
        self.assertFalse(card["rows"])
        self.assertNotIn("analytics.judge", self.model.calls)

    def test_bad_or_negative_judge_reply_withholds_chart(self):
        for verdict in ["FAIL", "stale", "omitted", "duplicate", "foreign"]:
            with self.subTest(verdict=verdict):
                self.model = Replies()
                self.model.verdicts = iter([verdict])
                result = self.analyze()
                card, = result["findings"]
                self.assertEqual(card["state"], "UNRESOLVED")
                self.assertFalse(card["rows"])
                expected = "FAIL" if verdict == "FAIL" else "UNKNOWN"
                self.assertIn(expected, {v["status"] for v in result["verdicts"][0]["checks"]})

    def test_repeated_claim_stops(self):
        self.model.claims = iter(["Change of {{v1}} kg."] * 2)
        self.model.verdicts = iter(["FAIL"])
        self.model.repairs = iter(["revise_claim"])
        result = self.analyze()
        self.assertEqual(result["findings"][0]["reason"], "repeated_claim")
        self.assertEqual(self.model.calls.count("analytics.judge"), 1)

    def test_last_retry_is_checked_against_original_contract(self):
        self.model.claims = iter(["All material rose by {{v1}} kg.", "Recovery rose by {{v1}} kg.",
                                  "Recovery rose by {{v1}} kg excluding liquid waste."])
        self.model.verdicts = iter(["FAIL", "FAIL", "PASS"])
        self.model.repairs = iter(["add_evidence", "revise_claim"])
        result = self.analyze()
        logs = result["verdicts"]
        self.assertEqual([v["state"] for v in logs], ["INCOMPLETE", "INCOMPLETE", "SUPPORTED"])
        self.assertEqual(len({v["contract_hash"] for v in logs}), 1)
        self.assertNotEqual(logs[0]["result_id"], logs[1]["result_id"])
        self.assertEqual(logs[1]["result_id"], logs[2]["result_id"])
        self.assertEqual(result["tasks"][-1]["depends_on"], logs[1]["claim_id"])
        self.assertEqual(logs[-1]["remaining"], 0)
        self.assertEqual(result["findings"][0]["claim"], "Recovery rose by 7 kg excluding liquid waste.")
