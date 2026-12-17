"""Exercise the CLI path, persisted artifacts, refinement gates and model boundaries."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

from reportlab.pdfgen.canvas import Canvas

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_civitas import _pages, run
from echoinsight.civitas.analytics import analyze
from echoinsight.civitas.discovery import discover


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def rows(*lines):
    return [dict(id=f"r{i}", doc_id="d", page=1, text=line, kind="quote", method="native")
            for i, line in enumerate(lines)]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.emit = lambda e, **fields: self.events.append((e, fields))

    def test_run_manifest_trace_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            pdf = out / "brief.pdf"
            c = Canvas(str(pdf))
            c.drawString(40, 740, "Net rental income increased.")
            c.showPage()
            c.drawString(40, 740, "Lower repair costs.")
            c.save()
            d1, d2 = [run(pdf, out, pages=_pages("1,1-2")) for _ in range(2)]
            self.assertNotEqual(d1, d2)
            for d in (d1, d2):
                m = json.loads((d / "manifest.json").read_text())
                self.assertEqual(m["status"], "complete")
                self.assertEqual(m["records"], 2)
                for name, digest in m["sha256"].items():
                    self.assertEqual(hashlib.sha256((d / name).read_bytes()).hexdigest(), digest)
                log = load(d / "trace.jsonl")
                self.assertEqual([v["seq"] for v in log], list(range(1, m["event_count"] + 1)))
                self.assertEqual([v["cache_hit"] for v in log if v["event"] == "ingest.page"], [d == d2] * 2)
                self.assertEqual(log[-1]["event"], "run.finish")
                self.assertIn("Where to look", (d / "report.html").read_text())
            for name in ["questions", "findings", "decisions", "records"]:
                self.assertEqual(load(d1 / f"{name}.jsonl"), load(d2 / f"{name}.jsonl"))

    def test_failed_run_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            pdf = out / "wrong.pdf"
            pdf.write_text("private content")
            with self.assertRaises(ValueError):
                run(pdf, out)
            log, = out.glob("*/trace.jsonl")
            self.assertNotIn("private content", log.read_text())
            self.assertEqual(load(log)[-1]["event"], "run.error")
            self.assertEqual(load(log.parent / "manifest.json")[0]["status"], "failed")
            self.assertFalse((log.parent / "report.html").exists())

    def test_no_application_rate_from_two_quotes(self):
        records = rows("The form goes into a PDF.", "Applications are seldom complete.")
        disc = discover(records, None, self.emit)
        result = analyze(records, disc, None, self.emit)
        blocked, evidence = result["findings"][:2]
        self.assertEqual(blocked["state"], "UNRESOLVED")
        self.assertFalse(blocked["rows"])
        self.assertEqual(evidence["parent_id"], blocked["id"])
        self.assertEqual(evidence["state"], "SUPPORTED")
        self.assertEqual(evidence["kind"], "evidence")

    def test_refinement_keeps_criteria_and_global_counts(self):
        records = rows("I complain about repairs.", "Resident call for evidence quote")
        disc = discover(records, None, self.emit)
        disc["catalog"] = []
        result = analyze(records, disc, None, self.emit)
        self.assertEqual(len(result["focused"]), 1)
        self.assertFalse(disc["catalog"])
        self.assertEqual(result["findings"][0]["state"], "SUPPORTED")
        hashes = [p["criteria_sha256"] for e, p in self.events if "criteria_sha256" in p]
        self.assertEqual(len(hashes), 3)
        self.assertEqual(len(set(hashes)), 1)

    def test_headers_do_not_win_navigation(self):
        records = rows(*(["Repeat title"] * 6 + ["Water damage"]))
        disc = discover(records, None, self.emit)
        findings = analyze(records, disc, None, self.emit)["findings"]
        self.assertEqual(findings[0]["rows"], [dict(label="water damage", value="1")])

    def test_scopes_and_unknown_order(self):
        records = rows("The form goes into a PDF.", "Applications are seldom complete.")
        disc = discover(records, None, self.emit)
        model = Mock()
        model.generate.return_value = {"order": ["unexpected"]}
        with self.assertRaises(ValueError):
            analyze(records, disc, model, self.emit)
        records[1]["doc_id"] = "foreign"
        with self.assertRaises(ValueError):
            analyze(records, disc, None, self.emit)

    def test_semantic_rejection_cannot_publish_an_unverified_claim(self):
        records = rows("Tenants describe water damage.")
        disc = discover(records, None, self.emit)
        fid = disc["catalog"][0]["id"]
        good = dict(feature_id=fid, record_id="r0", question="What requires inspection?",
                    claim="A tenant reports water damage.", next_step="Inspect the unit.")
        for proposed, verdict, state in [(good, "supported", "SUPPORTED"),
                                         (good, "uncertain", "UNRESOLVED"),
                                         (dict(good, record_id="r7"), "supported", None),
                                         (dict(good, claim="10 tenants."), "supported", None)]:
            model = Mock()
            model.generate.side_effect = [proposed, {"verdict": verdict}]
            findings = analyze(records, disc, model, self.emit)["findings"]
            cards = [f for f in findings if f["operator"] == "read_evidence"]
            if state is None:
                self.assertFalse(cards)
                self.assertEqual(model.generate.call_count, 1)
            else:
                self.assertEqual(cards[0]["state"], state)
                if state == "UNRESOLVED":
                    self.assertNotIn(good["claim"], str(cards))
