"""Regression tests for input grounding, dynamic features and frozen coverage."""

import json
import unittest
from contextlib import ExitStack
from unittest.mock import patch

from echoinsight.classify_agent import ClassifyAgent
from echoinsight.master_agent import MasterAgent
from echoinsight.validation_agent import ValidationAgent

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

    def test_actual_v2_methods_drive_document_profile(self):
        model = ScriptedModel()
        hooks = [(MasterAgent, "extract_initial_features"), (MasterAgent, "dedupe_features"),
                 (MasterAgent, "route_review"), (MasterAgent, "generate_dynamic_features"),
                 (ClassifyAgent, "classify_one"), (ValidationAgent, "validate")]
        with ExitStack() as ctx:
            spies = [ctx.enter_context(patch.object(owner, name, autospec=True,
                     side_effect=getattr(owner, name))) for owner, name in hooks]
            result = discover(self.rows, model, self.emit, max_features=2)
            for spy in spies:
                spy.assert_called()
        self.assertEqual(len(result["catalog"]), 2)
        self.assertEqual(len(result["sample_map"]), 4)
        for decision in result["decisions"]:
            self.assertIsNone(decision["score"])
            self.assertTrue(decision["revision"] and decision["definition_version"])
            if decision["relevant"]:
                row = next(r for r in self.rows if r["id"] == decision["record_id"])
                self.assertEqual(row["text"][decision["start"]:decision["end"]],
                                 decision["evidence_span"])

    def test_stratified_sample_is_seeded_and_ignores_hidden_labels(self):
        rows = [record(i, "PDF submitted", "a" if i < 5 else "b") for i in range(10)]
        one, two = ScriptedModel(), ScriptedModel()
        old = discover(rows, one, self.emit, sample_size=2, seed=19)
        new = discover([dict(r, hidden_answer="changed") for r in rows], two, self.emit,
                       sample_size=2, seed=19)
        self.assertEqual(one.calls, two.calls)
        self.assertEqual(old["sample"], new["sample"])
        self.assertEqual({r["doc_id"] for r in rows if r["id"] in old["sample"]}, {"a", "b"})

    def test_conflicting_definitions_keep_separate_lineage(self):
        class Conflict(ScriptedModel):
            def generate(self, stage, instruction, payload):
                raw = super().generate(stage, instruction, payload)
                if stage == "discovery.propose":
                    original = raw["features"][0]
                    raw["features"].extend([original, dict(original, exclude="Alternative scope")])
                return raw

        result = discover(self.rows[:3], Conflict(), self.emit, max_features=3)
        self.assertEqual(len(result["catalog"]), 1)
        self.assertTrue(any(c["status"] == "held" and c["reason"] == "name_collision"
                            for c in result["candidates"]))
        self.assertTrue(all("raw" in c for c in result["candidates"]))

    def test_empty_or_factually_unconfirmed_candidate_is_never_fabricated(self):
        class Empty(ScriptedModel):
            def generate(self, stage, instruction, payload):
                if stage == "discovery.classify":
                    return {"decisions": []}
                if stage == "discovery.expand":
                    return {"features": []}
                return super().generate(stage, instruction, payload)

        result = discover(self.rows, Empty(), self.emit)
        self.assertEqual(result["catalog"], [])
        self.assertEqual(result["candidates"][0]["reason"], "unconfirmed_support")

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

    def test_two_repairs_and_final_check_with_zero_remaining_budget(self):
        class TwoGaps(ScriptedModel):
            def generate(self, stage, instruction, payload):
                if stage == "discovery.validate":
                    topic = {1: "missing", 2: "damage"}.get(len(payload["features"]), "")
                    return {"checks": [{"record_id": "r1", "covered": not topic, "missing_quote": topic}]}
                raw = super().generate(stage, instruction, payload)
                if stage == "discovery.expand":
                    quote = payload["missing_quote"]
                    raw["features"][0].update(name=quote, description="About " + quote,
                        support=[{"record_id": "r1", "quote": quote}])
                return raw

        result = discover([record(1, "PDF missing damage")], TwoGaps(), self.emit, max_features=3)
        self.assertEqual([f["name"] for f in result["catalog"]], ["pdf", "missing", "damage"])
        self.assertFalse(result["gaps"])
        self.assertEqual([e["covered"] for kind, e in self.events if kind == "discovery.validate"],
                         [False, False, True])

    def test_invalid_input_and_provider_error(self):
        self.assertEqual(discover([], ScriptedModel(), self.emit)["catalog"], [])
        with self.assertRaisesRegex(ValueError, "configured model"):
            discover(self.rows, None, self.emit)
        with self.assertRaises(ValueError):
            discover(self.rows + [self.rows[0]], ScriptedModel(), self.emit)

        class Failed:
            def generate(self, *args):
                raise RuntimeError("unavailable")

        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            discover(self.rows, Failed(), self.emit)


if __name__ == "__main__":
    unittest.main()
