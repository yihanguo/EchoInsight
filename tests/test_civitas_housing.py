"""Offline contract tests for typed measurement extraction across unrelated sources."""
import unittest
from unittest.mock import Mock

from echoinsight.civitas.facts import extract_facts


def record(id_, text, page=1, **fields):
    r = dict(id=id_, page=page, doc_id="d", revision="v", method="native")
    if isinstance(text, list):
        r.update(kind="table_row", cells=text, text=" | ".join(text))
    else:
        r.update(kind="text", text=text)
    return dict(r, **fields)


def bind(t, **fields):
    proposal = dict(token_id=t["id"], evidence_ids=[t["record_id"]], metric="output", entity="Plant",
                    scope="line B", period="undated", unit="kg", scale=1, direction="as_printed", cue="")
    return dict(proposal, **fields)


class FactTests(unittest.TestCase):
    def extract(self, records, select):
        self.events = []
        self.model = Mock()
        self.model.generate.side_effect = lambda stage, prompt, batch: {
            "facts": [p for t in batch["tokens"] if (p := select(t))]}
        return extract_facts(records, self.model, lambda e, **kw: self.events.append((e, kw)))

    def test_aligned_period_scale_accounting_sign_and_provenance(self):
        rows = [record("title", "EUR in thousands"), record("head", ["Line", "2025", "2024"]),
                record("row", ["Transit", "€(12.40)", "€42"])]
        def pick(t):
            if t["record_id"] == "row":
                return bind(t, period="2025" if "(" in t["raw"] else "2024", scale=1000, unit="EUR",
                            evidence_ids=["row", "head", "title"])
        cur, prev = self.extract(rows, pick)
        self.assertEqual(cur["value"], "-12400.00")
        self.assertEqual(cur["precision"], "10.00")
        self.assertEqual(cur["occurrences"][0]["cell_id"], "row.c2")
        self.assertEqual(prev["value"], "42000")
        bad = self.extract(rows, lambda t: dict(pick(t), period="2024") if "(" in t["raw"] else None)
        self.assertFalse(bad)
        self.assertTrue(any(v.get("reason") == "period_column_mismatch" for _, v in self.events))

    def test_direction_must_be_local_and_signed_without_inventing_scale(self):
        rows = [record("body", "Higher output of 5.0 million kg offset by lower yield of 2.3 million kg.")]
        def pick(t):
            if t["raw"] == "2.3":
                return bind(t, scale=1000000, direction="negative", cue="lower yield of 2.3")
        result, = self.extract(rows, pick)
        self.assertEqual(result["value"], "-2300000.0")
        self.assertEqual(result["precision"], "100000.0")
        for cue in ("lower yield", "Higher output of 5.0", "fictional 2.3"):
            held, = self.extract(rows, lambda t: dict(pick(t), cue=cue) if pick(t) else None)
            self.assertEqual(held["status"], "ambiguous")
            self.assertIsNone(held["value"])
        self.assertFalse(self.extract(rows, lambda t: bind(t, scale=1000)))

    def test_suppression_missing_zero_and_ambiguous_are_distinct(self):
        rows = [record("response", ["Utilization", "0%", "—", "N/A", "-"]),
                record("note", "Small groups suppressed.")]
        states = {"0%": "as_printed", "—": "suppressed", "N/A": "missing", "-": "as_printed"}
        facts = self.extract(rows, lambda t: bind(t, unit="%", direction=states[t["raw"]],
                                                  scope=t["id"], evidence_ids=["response", "note"]))
        self.assertEqual([f["status"] for f in facts], ["observed", "suppressed", "missing", "ambiguous"])
        self.assertEqual([f["value"] for f in facts], ["0", None, None, None])

    def test_dedupe_preserves_citations_and_quarantines_conflicts(self):
        doc = [record("r", "Total output was 42 kg."), record("r2", "Output 42.0 kg", page=2)]
        fact, = self.extract(doc, bind)
        self.assertEqual(fact["evidence_ids"], ["r", "r2"])
        self.assertEqual(len(fact["occurrences"]), 2)
        new, = self.extract(doc + [record("other", "Output 43 kg", page=3)], bind)
        self.assertEqual(new["id"], fact["id"])
        self.assertIsNone(new["value"])
        self.assertEqual(new["status"], "ambiguous")

    def test_unknown_references_and_malformed_values(self):
        doc = [record("r", ["Material", "£20"])]
        for patch in [dict(token_id="bogus"), dict(evidence_ids=["other"]), dict(period="2000"),
                      dict(value=12), dict(scale=True), dict(unit="USD"), dict(scale=1000),
                      dict(evidence_ids=[{}]), dict(cue={}), dict(direction="approve")]:
            self.assertEqual(self.extract(doc, lambda t: dict(bind(t, unit="GBP"), **patch)), [])
        with self.assertRaises(ValueError):
            extract_facts(doc, None, self.events.append)
        invalid = Mock()
        invalid.generate.return_value = {"facts": "not structured"}
        with self.assertRaises(ValueError):
            extract_facts(doc, invalid, self.events.append)

    def test_no_cross_document_or_ocr_bindings_and_no_hidden_prompt_fields(self):
        doc = [record("a", "34 containers", hidden="SECRET"), record("b", "35 containers", method="ocr")]
        fact, = self.extract(doc, bind)
        self.assertEqual(fact["record_id"], "a")
        self.assertNotIn("SECRET", str(self.model.generate.call_args_list))
        with self.assertRaises(ValueError):
            self.extract([doc[0], dict(doc[1], doc_id="x")], bind)

    def test_batching_does_not_recount_an_operand(self):
        doc = [record(f"r{i}", f"Output was {i} kg.") for i in range(27)]
        facts = self.extract(doc, lambda t: bind(t, scope=t["record_id"]))
        self.assertEqual(len(facts), 27)
        self.assertEqual(self.model.generate.call_count, 3)
        for call in self.model.generate.call_args_list:
            self.assertEqual(call.args[0], "facts.extract")
            self.assertLessEqual(len(call.args[2]["tokens"]), 12)
