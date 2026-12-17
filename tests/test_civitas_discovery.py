"""Regression tests for input grounding, dynamic features and frozen coverage."""

import json
import unittest

from echoinsight.civitas.discovery import discover


def record(index, text, doc="d"):
    return {"id": f"r{index}", "page": index, "doc_id": doc, "kind": "quote",
            "text": text, "hidden_answer": "never_send_this"}


class ScriptedModel:
    """Deliberately misses an intake feature until the validator reports a gap."""

    def __init__(self):
        self.calls = []

    def generate(self, stage, instruction, payload):
        self.calls.append((stage, payload))
        rows = payload["records"]
        if stage in ("discovery.propose", "discovery.expand"):
            word = "PDF" if stage == "discovery.propose" else "missing"
            return {"features": [{"name": word.lower(), "description": f"Mentions {word}",
                                  "exclude": "other topics",
                                  "support": [{"record_id": rows[0]["id"], "quote": word}]}]}
        if stage == "discovery.classify":
            return {"decisions": [
                {"record_id": row["id"], "feature_id": feature["id"],
                 "relevant": word in row["text"], "quote": word if word in row["text"] else ""}
                for row in rows for feature in payload["features"]
                for word in [feature["description"].split()[-1]]]}
        if stage == "discovery.validate":
            return {"checks": [
                {"record_id": row["id"], "covered": bool(payload["matches"][row["id"]]),
                 "missing_quote": "" if payload["matches"][row["id"]] else "missing"}
                for row in rows]}
        raise AssertionError(stage)


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.rows = [record(1, "PDF missing fields"), record(2, "PDF submitted"),
                     record(3, "PDF retained"), record(4, "A missing form")]

    def emit(self, event, **fields):
        self.events.append((event, fields))

    def test_local_is_deterministic_and_evidence_is_exact(self):
        rows = [record(1, "Higher home sales volume, offset by lower selling prices."),
                record(2, "The factory-built units are ready.")]
        result = discover(rows, None, self.emit)
        self.assertEqual(result, discover(rows, None, self.emit))
        self.assertEqual(result["mode"], "literal")
        self.assertIn("higher_home_sales_volume", {f["name"] for f in result["catalog"]})
        self.assertIn("lower_selling_prices", {f["name"] for f in result["catalog"]})
        self.assertIn("factory_built_units", {f["name"] for f in result["catalog"]})
        for decision in result["decisions"]:
            self.assertIsNone(decision["score"])
            if decision["relevant"]:
                row = next(r for r in rows if r["id"] == decision["record_id"])
                self.assertEqual(row["text"][decision["start"]:decision["end"]],
                                 decision["evidence_span"])
        self.assertNotIn("selling prices", json.dumps(self.events))

    def test_stratified_sample_and_local_expansion(self):
        rows = [record(1, "Lower volume"), record(2, "Utilities"), record(3, "Repairs", "b")]
        result = discover(rows, None, self.emit, sample_size=2)
        self.assertEqual(result["sample"], ["r1", "r3"])
        self.assertEqual(result["catalog"][-1]["name"], "utilities")
        self.assertEqual(result["catalog"][-1]["origin"], "dynamic")
        self.assertEqual(len(result["decisions"]), 9)
        self.assertEqual(result["gaps"], [])

    def test_late_feature_backfills_earlier_rows_and_rechecks_at_limit(self):
        model = ScriptedModel()
        result = discover(self.rows, model, self.emit, sample_size=3, max_features=2)
        self.assertEqual(result["mode"], "model")
        self.assertEqual(len(result["decisions"]), 8)
        self.assertEqual(result["gaps"], [])
        late = result["catalog"][-1]
        self.assertEqual(late["origin"], "dynamic")
        self.assertEqual(late["support"], ["r1", "r4"])
        self.assertEqual([stage for stage, _ in model.calls], [
            "discovery.propose", "discovery.classify", "discovery.validate",
            "discovery.expand", "discovery.classify", "discovery.validate"])
        self.assertNotIn("never_send_this", json.dumps(model.calls))
        self.assertNotIn("missing fields", json.dumps(self.events))
        self.assertTrue(any(e == "discovery.classify" and data["backfill"]
                            for e, data in self.events))

    def test_no_budget_means_gap_stays_visible(self):
        result = discover(self.rows, ScriptedModel(), self.emit, max_features=1)
        self.assertEqual([g["record_id"] for g in result["gaps"]], ["r4"])

    def test_malformed_or_missing_decisions_never_become_negatives(self):
        class Broken(ScriptedModel):
            def generate(self, stage, instruction, payload):
                answer = super().generate(stage, instruction, payload)
                if stage == "discovery.classify":
                    decisions = answer["decisions"]
                    decisions[1]["relevant"] = "true"
                    decisions[2]["quote"] = "fabricated text"
                    decisions.pop()
                return answer

        result = discover(self.rows, Broken(), self.emit)
        self.assertEqual([d["relevant"] for d in result["decisions"]],
                         [True, None, None, None])
        self.assertEqual([d["reason"] for d in result["gaps"]], ["unknown"] * 3)

    def test_unknown_validation_cannot_trigger_expansion_or_approval(self):
        class Broken(ScriptedModel):
            def generate(self, stage, instruction, payload):
                answer = super().generate(stage, instruction, payload)
                if stage == "discovery.validate":
                    answer["checks"][0]["covered"] = "true"
                    answer["checks"][-1]["missing_quote"] = "fabricated gap"
                return answer

        result = discover(self.rows, Broken(), self.emit)
        self.assertEqual([g["record_id"] for g in result["gaps"]], ["r1", "r4"])
        self.assertEqual(len(result["catalog"]), 1)

    def test_an_unknown_source_cannot_seed_the_catalog(self):
        class Broken(ScriptedModel):
            def generate(self, stage, instruction, payload):
                answer = super().generate(stage, instruction, payload)
                if "features" in answer:
                    answer["features"][0]["support"][0]["record_id"] = "other_doc"
                return answer

        result = discover(self.rows, Broken(), self.emit)
        self.assertEqual(result["catalog"], [])
        self.assertTrue(all(c["status"] == "rejected" for c in result["candidates"]))
        self.assertEqual(len(result["gaps"]), 4)

    def test_long_record_one_parent_and_bounded_prompts(self):
        row = record(1, "PDF " * 3500)
        model = ScriptedModel()
        result = discover([row], model, self.emit)
        self.assertEqual(result["catalog"][0]["support"], ["r1"])
        self.assertEqual(len(result["decisions"]), 1)
        for _, payload in model.calls:
            self.assertLessEqual(sum(len(r["text"]) for r in payload["records"]), 6000)
            self.assertLessEqual(len(payload["records"]), 4)

    def test_invalid_input_and_provider_error(self):
        self.assertEqual(discover([], None, self.emit)["catalog"], [])
        with self.assertRaises(ValueError):
            discover(self.rows + [self.rows[0]], None, self.emit)

        class Failed:
            def generate(self, *args):
                raise RuntimeError("unavailable")

        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            discover(self.rows, Failed(), self.emit)


if __name__ == "__main__":
    unittest.main()
