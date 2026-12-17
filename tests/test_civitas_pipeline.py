"""Exercise a real PDF, V2 agents, provider serialization and analytics without live traffic."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from reportlab.pdfgen.canvas import Canvas

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_civitas import run
from echoinsight.civitas import providers
from echoinsight.civitas.trace import CallLimit, ReplayError


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pdf = self.root / "example.pdf"
        self.source = "Tenants report a broken elevator."
        canvas = Canvas(str(self.pdf))
        canvas.drawString(40, 740, self.source)
        canvas.save()
        self.key = "private-test-credential"
        self.stages = []
        self.question = "Which reported issue warrants inspection?"
        self.opts = dict(provider="openai", model_id="unit-model", record_calls=True, max_features=1)
        original = providers._Model.generate

        def observe(client, stage, instruction, payload):
            self.stages.append(stage)
            return original(client, stage, instruction, payload)

        def apply(context):
            value = context.start()
            self.addCleanup(context.stop)
            return value

        apply(patch.dict(os.environ, OPENAI_API_KEY=self.key))
        apply(patch.object(providers._Model, "generate", observe))
        self.post_mock = apply(patch.object(providers, "_post", side_effect=self.post))

    def post(self, endpoint, data, headers, timeout):
        self.assertEqual(endpoint, "https://api.openai.com/v1/responses")
        self.assertEqual(headers["Authorization"], "Bearer " + self.key)
        self.assertNotIn(self.key.encode(), data)
        body = json.loads(data)
        self.assertEqual(body["model"], "unit-model")
        self.assertFalse(body["store"])
        payload = json.loads(body["input"].removeprefix("JSON data:\n"))
        result = self.answer(self.stages[-1], payload)
        message = dict(type="message", role="assistant",
                       content=[dict(type="output_text", text=json.dumps(result))])
        return 200, json.dumps(dict(status="completed", output=[message],
                                    usage=dict(input_tokens=100, output_tokens=20))).encode()

    def answer(self, stage, payload):
        if stage == "facts.extract":
            return {"facts": []}
        if stage.startswith("discovery."):
            row, = payload["records"]
            self.assertEqual(row["text"], self.source)
            self.rid = row["id"]
            cite = dict(record_id=self.rid, quote="broken elevator")
            if stage == "discovery.propose":
                return dict(features=[dict(name="lift_outage", description="Unavailable lift",
                                           exclude="Other repairs", support=[cite])])
            if stage == "discovery.classify":
                return dict(decisions=[dict(cite, feature_id=payload["features"][0]["id"],
                                            relevant=True)])
            if stage == "discovery.validate":
                return dict(checks=[dict(record_id=self.rid, covered=True, missing_quote="")])
        if stage == "analytics.plan":
            match, = payload["profile"]["evidence"]
            self.assertEqual(match["record_id"], self.rid)
            self.assertEqual(match["excerpt"], "broken elevator")
            return dict(questions=[dict(question=self.question, decision="Prioritize maintenance.",
                                        countercheck="Check for a later repair record.",
                                        intent="qualitative", feature_ids=[match["feature_id"]],
                                        evidence_ids=[self.rid], tool="read_evidence", fact_ids=[],
                                        feasibility="EXECUTABLE", missing="", parent=0)])
        if stage == "analytics.criteria":
            return dict(additional=[], unexpressed=[])
        if stage == "analytics.draft":
            return dict(title="Elevator availability", claim=self.source,
                        next_step="Inspect the elevator.", view="evidence", result_id=payload["result_id"])
        if stage == "analytics.judge":
            self.assertIn(self.rid, payload["sources"])
            return dict(verdicts=[dict(criterion_id=key, claim_id=payload["claim_id"],
                                       verdict="PASS", evidence_ids=[self.rid],
                                       reason_code="supported", gap="") for key in payload["rubrics"]])
        self.fail("Unexpected stage " + stage)

    def test_pdf_to_report_and_offline_replay(self):
        first = run(self.pdf, self.root, **self.opts)
        expected = {"discovery.propose", "discovery.classify", "discovery.validate",
                    "analytics.plan", "analytics.criteria", "analytics.draft", "analytics.judge"}
        self.assertTrue(expected.issubset(self.stages), self.stages)
        calls = rows(first / "calls.jsonl")
        summary = json.loads((first / "manifest.json").read_text())
        self.assertEqual(summary["reported_tokens"]["input_tokens"], 100 * len(calls))
        self.assertEqual(summary["http_attempts"], len(calls))
        self.assertEqual([c["request"]["stage"] for c in calls], self.stages)
        self.assertEqual(self.post_mock.call_count, len(calls))
        events = rows(first / "trace.jsonl")
        self.assertEqual([e["seq"] for e in events], list(range(1, len(events) + 1)))
        self.assertEqual(sum(e["event"] == "model.response" for e in events), len(calls))
        self.assertNotIn(self.source, (first / "trace.jsonl").read_text())
        self.assertTrue(json.loads((first / "criteria.json").read_text()))
        snapshot = first / "snapshot"
        manifest = json.loads((snapshot / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "frozen")
        self.assertEqual(rows(snapshot / "records.jsonl")[0]["id"], self.rid)
        for name, digest in manifest["sha256"].items():
            self.assertEqual(hashlib.sha256((snapshot / name).read_bytes()).hexdigest(), digest)
        for path in first.rglob("*"):
            if path.is_file():
                self.assertNotIn(self.key.encode(), path.read_bytes(), path.name)
        self.assertEqual(rows(first / "questions.jsonl")[0]["question"], self.question)
        card, = rows(first / "findings.jsonl")
        self.assertEqual(card["state"], "SUPPORTED")
        self.assertIn(self.source, (first / "report.html").read_text())
        del os.environ["OPENAI_API_KEY"]
        self.post_mock.reset_mock()
        replay = run(self.pdf, self.root, replay_from=first, **self.opts)
        self.post_mock.assert_not_called()
        self.assertNotEqual(first, replay)
        self.assertEqual(rows(first / "findings.jsonl"), rows(replay / "findings.jsonl"))

    def test_missing_criteria_call_stops_offline_replay(self):
        first = run(self.pdf, self.root, **self.opts)
        log = first / "calls.jsonl"
        calls = [line for line in log.read_text().splitlines(keepends=True)
                 if json.loads(line)["request"]["stage"] != "analytics.criteria"]
        log.write_text("".join(calls))
        self.post_mock.reset_mock()
        with self.assertRaises(ReplayError):
            run(self.pdf, self.root, replay_from=first, **self.opts)
        self.post_mock.assert_not_called()

    def test_no_network_after_budget_exhaustion(self):
        with self.assertRaises(CallLimit):
            run(self.pdf, self.root, max_calls=1, **self.opts)
        self.assertEqual(self.post_mock.call_count, 1)
        directory, = self.root.glob("*/trace.jsonl")
        directory = directory.parent
        self.assertEqual(json.loads((directory / "manifest.json").read_text())["status"], "failed")
        self.assertFalse((directory / "report.html").exists())
        self.assertEqual(len(rows(directory / "calls.jsonl")), 1)
        self.post_mock.reset_mock()
        resumed = run(self.pdf, self.root, resume_from=directory, **self.opts)
        stats = json.loads((resumed / "manifest.json").read_text())["calls"]
        self.assertEqual(stats["cache_hits"], 1)
        self.assertEqual(stats["api_calls"], self.post_mock.call_count)
        self.assertEqual(self.stages.count("discovery.propose"), 1)
        self.assertEqual(rows(resumed / "findings.jsonl")[0]["state"], "SUPPORTED")

    def test_model_selects_a_comparison_and_code_binds_the_result(self):
        self.source += " Downtime in April was 9 hours and in May was 4 hours."
        canvas = Canvas(str(self.pdf))
        canvas.drawString(40, 740, self.source)
        canvas.save()
        self.question = "How did downtime change between April and May?"
        respond = self.answer

        def compare(stage, payload):
            if stage == "facts.extract":
                return dict(facts=[dict(token_id=t["id"], metric="downtime", entity="building",
                                        scope="elevator", period=month, unit="hours", scale=1,
                                        direction="as_printed", cue="", evidence_ids=[t["record_id"]])
                                   for t, month in zip(payload["tokens"], ["April", "May"])])
            result = respond(stage, payload)
            if stage == "analytics.plan":
                keys = {item["period"]: item["id"] for item in payload["profile"]["facts"]}
                result["questions"][0].update(intent="comparative", tool="difference",
                                              fact_ids=[keys["April"], keys["May"]])
            if stage == "analytics.criteria":
                result["additional"] = ["distinct_periods"]
            if stage == "analytics.draft":
                result.update(view="bars", claim="April exceeded May by {{v1}} hours.")
            return result

        self.answer = compare
        directory = run(self.pdf, self.root, **self.opts)
        finding, = rows(directory / "findings.jsonl")
        self.assertEqual(finding["state"], "SUPPORTED")
        self.assertEqual(finding["rows"][0]["value"], "5")
        self.assertEqual(finding["kind"], "bars")
        self.assertIn({"name": "distinct_periods", "status": "PASS"}, finding["checks"])
        result, = rows(directory / "results.jsonl")
        self.assertEqual(result["result_id"], finding["result_id"])
        self.assertIn("April exceeded May by 5 hours.", (directory / "report.html").read_text())

    def test_no_fallback_after_auth_error(self):
        self.post_mock.side_effect = None
        self.post_mock.return_value = (401, None)
        with self.assertRaisesRegex(providers.ProviderError, "http_401"):
            run(self.pdf, self.root, **self.opts)
        self.post_mock.assert_called_once()
        trace, = self.root.glob("*/trace.jsonl")
        self.assertIn("http_401", trace.read_text())
        self.assertNotIn(self.key, trace.read_text())
        self.assertFalse((trace.parent / "report.html").exists())

    def test_empty_plan_does_not_invent_a_question(self):
        respond = self.answer
        self.answer = lambda s, p: {"questions": []} if s == "analytics.plan" else respond(s, p)
        self.opts["record_calls"] = False
        directory = run(self.pdf, self.root, **self.opts)
        self.assertIn("analytics.plan", self.stages)
        self.assertNotIn("analytics.draft", self.stages)
        self.assertFalse(rows(directory / "questions.jsonl"))
        self.assertFalse(rows(directory / "findings.jsonl"))
        self.assertFalse((directory / "calls.jsonl").exists())

    def test_revision_requires_new_judgment_under_the_same_criteria(self):
        respond = self.answer

        def revise(stage, payload):
            if stage == "analytics.refine":
                return dict(action="revise_claim", target="entailment", record_id="")
            result = respond(stage, payload)
            if stage == "analytics.draft" and self.stages.count(stage) == 1:
                result["claim"] = "Every elevator is broken."
            if stage == "analytics.judge" and self.stages.count(stage) == 1:
                verdict, = [v for v in result["verdicts"] if v["criterion_id"] == "entailment"]
                verdict.update(verdict="FAIL", reason_code="overstatement", gap="Unsupported scope.")
            return result

        self.answer = revise
        directory = run(self.pdf, self.root, **self.opts)
        attempts = [e for e in rows(directory / "trace.jsonl") if e["event"] == "analytics.validate"]
        self.assertEqual([a["state"] for a in attempts], ["INCOMPLETE", "SUPPORTED"])
        self.assertEqual(attempts[0]["contract_hash"], attempts[1]["contract_hash"])
        self.assertEqual(attempts[0]["result_id"], attempts[1]["result_id"])
        self.assertNotEqual(attempts[0]["claim_id"], attempts[1]["claim_id"])
        self.assertEqual(self.stages.count("analytics.judge"), 2)
        self.assertNotIn("Every elevator", (directory / "report.html").read_text())

    def test_reject_invalid_document_before_first_request(self):
        self.pdf.write_bytes(b"not a pdf")
        with self.assertRaises(ValueError):
            run(self.pdf, self.root, **self.opts)
        self.post_mock.assert_not_called()
        trace, = self.root.glob("*/trace.jsonl")
        self.assertNotIn("not a pdf", trace.read_text())
        self.assertFalse((trace.parent / "report.html").exists())

    def test_extra_predicate_requires_evidence_before_interpretation(self):
        respond = self.answer
        self.answer = lambda s, p: (dict(additional=["multiple_records"], unexpressed=[])
                                    if s == "analytics.criteria" else respond(s, p))
        directory = run(self.pdf, self.root, **self.opts)
        finding, = rows(directory / "findings.jsonl")
        self.assertEqual(finding["state"], "UNRESOLVED")
        self.assertEqual(finding["reason"], "multiple_records")
        self.assertNotIn("analytics.judge", self.stages)

    def test_missing_key_and_removed_local_mode(self):
        del os.environ["OPENAI_API_KEY"]
        with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
            run(self.pdf, self.root, **self.opts)
        with self.assertRaises(ValueError):
            run(self.pdf, self.root, provider="local")
        self.post_mock.assert_not_called()
