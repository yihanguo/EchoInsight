"""The calculators receive facts alone. No source-specific parsers or reference answers."""
import unittest
from copy import deepcopy
from decimal import localcontext
from unittest.mock import patch

from echoinsight.analytics.tools import TOOLS, execute, verify


def fact(name, value, period="A", parent="", step="1", unit="kg"):
    key = name + "." + period
    return dict(id=key, metric=name, value=value, precision=step, period=period,
                scope="site", unit=unit, entity="group", status="observed",
                doc_id="d", record_id="r" + key, evidence_ids=["r" + key], part_of=parent)


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.operands = [fact("movement", "3.02", step="0.01"),
                         fact("arrivals", "6.0", parent="movement", step="0.1"),
                         fact("departures", "-3.0", parent="movement", step="0.1")]

    def checked(self, name, operands):
        result = execute(name, operands)
        # Verify from the original snapshot even if the executor cannot run again.
        with patch("echoinsight.analytics.tools.execute", side_effect=AssertionError):
            self.assertTrue(verify(name, operands, result))
        return result

    def test_all_operators_and_declared_output_units(self):
        self.assertEqual(set(TOOLS), {"lookup", "difference", "compare", "sum", "ratio", "share", "reconcile"})
        first, second = fact("yield", "13", unit="%"), fact("yield", "10", period="B", unit="%")
        self.assertEqual(self.checked("lookup", [first])["rows"][0]["value"], "13")
        cmp_rows = self.checked("compare", [first, second])["rows"]
        self.assertEqual([r["value"] for r in cmp_rows], ["13", "10"])
        result = self.checked("difference", [second, first])
        self.assertEqual(result["unit"], "percentage points")
        self.assertEqual(result["rows"][0]["value"], "-3")
        self.assertEqual(self.checked("sum", self.operands[1:])["rows"][-1]["value"], "3")

    def test_rounding_and_true_discrepancy(self):
        report = self.checked("reconcile", self.operands)
        self.assertEqual(report["assessment"], "within_if_nearest")
        self.assertEqual([r["value"] for r in report["rows"][-2:]], ["0.02", "0.105"])
        self.assertFalse(report["rows"][0]["plot"])
        self.operands[0]["value"] = "4.03"
        report = self.checked("reconcile", self.operands)
        self.assertEqual(report["assessment"], "outside_if_nearest")
        self.assertTrue(all(c["status"] == "PASS" for c in report["checks"]))

    def test_exact_share_and_zero_denominator(self):
        cases = [fact("recycled", "1", parent="input"), fact("input", "3")]
        with localcontext() as ctx:
            ctx.prec = 3
            self.assertEqual(self.checked("ratio", cases)["rows"][0]["value"], "0.333333")
            result = self.checked("share", cases)
            self.assertEqual(result["unit"], "%")
            self.assertEqual(result["rows"][0]["value"], "33.3333")
            self.assertEqual(result["rows"][0]["denominator"], "3")
        cases[0]["value"] = "0"
        self.assertEqual(self.checked("share", cases)["rows"][0]["value"], "0")
        cases[1]["value"] = "0"
        for name in ("ratio", "share"):
            with self.assertRaisesRegex(ValueError, "nonpositive_denominator"):
                execute(name, cases)

    def test_independent_output_checks(self):
        result = self.checked("reconcile", self.operands)
        for key, value in [("unit", "tonnes"), ("assessment", "discrepancy"),
                           ("fact_ids", []), ("evidence_ids", []), ("checks", [])]:
            self.assertFalse(verify("reconcile", self.operands, dict(result, **{key: value})))
        for key, value in [("value", "-0.02"), ("label", "Alternative"), ("plot", True)]:
            changed = deepcopy(result)
            changed["rows"][-2][key] = value
            self.assertFalse(verify("reconcile", self.operands, changed))
        self.operands[-1]["value"] = "3.0"
        self.assertFalse(verify("reconcile", self.operands, result))

    def test_invalid_bindings_are_terminal(self):
        for key, value in [("part_of", ""), ("part_of", "other"), ("period", "B"),
                           ("scope", "world"), ("unit", "g"), ("entity", "other"),
                           ("doc_id", "foreign"), ("evidence_ids", ["invalid"]),
                           ("status", "suppressed"), ("status", "ambiguous"), ("status", "missing"),
                           ("precision", "-1"), ("value", "NaN"), ("value", "-3.12"),
                           ("value", None), ("value", True), ("value", "1e99")]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                execute("reconcile", self.operands[:2] + [dict(self.operands[-1], **{key: value})])

    def test_duplicates_unknown_calls_and_context(self):
        total, a, b = self.operands
        for tool, operands in [
            ("other", [a]), ("sum", [a]), ("sum", [a, a]),
            ("sum", [a, dict(a, id="clone")]), ("sum", [total, a]),
            ("difference", [a, b]), ("compare", [a, dict(a, id="x", period="undated")]),
            ("reconcile", [total, a]), ("share", [a, total]),
            ("sum", [dict(a, unit="%"), dict(b, unit="%")]),
            ("ratio", [dict(a, value="0.0000001", precision="0.0000001"), total]),
        ]:
            with self.subTest(tool=tool), self.assertRaises(ValueError):
                execute(tool, operands)

    def test_rechecks_signed_source_scale_and_precision(self):
        part = fact("a", "-900", step="100")
        part["occurrences"] = [dict(record_id=part["record_id"], raw="0.9",
                                    scale=1000, direction="negative", cue="fell 0.9")]
        self.checked("lookup", [part])
        for key, bad in [("scale", 1), ("direction", "positive"), ("cue", ""), ("raw", "9")]:
            broken = deepcopy(part)
            broken["occurrences"][0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                execute("lookup", [broken])
        with self.assertRaisesRegex(ValueError, "source_precision_mismatch"):
            execute("lookup", [dict(part, precision="1")])

    def test_duplicate_citations_do_not_change_amounts(self):
        total, a, b = self.operands
        result = self.checked("reconcile", self.operands)
        a["evidence_ids"].extend([a["record_id"], "additional"])
        other = self.checked("reconcile", self.operands)
        self.assertEqual(result["rows"], other["rows"])
        self.assertEqual(len(other["evidence_ids"]), 4)
        self.assertNotEqual(result["binding_sha256"], other["binding_sha256"])
