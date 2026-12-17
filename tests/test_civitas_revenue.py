import unittest

from echoinsight.civitas.revenue import revenue_cases


def disclosure():
    lines = [
        "June 30, 2023 ($ in thousands, except revenue per home sold) | June 30, 2022 | Change",
        "Net revenue: | |",
        "Factory-built housing $ 100,004 $ 80,000 $ 20,004 25.0 %",
        "Total homes sold 1,250 1,000 250 25.0 %",
        "The factory-built housing segment gained net revenue due to higher home sales volume of "
        "$30.0 million and lower average selling prices of $10.0 million.",
        "For fiscal 2023, we sold 1,000 homes Wholesale and 250 Retail versus "
        "700 homes Wholesale and 300 homes Retail in the prior year.",
        "$ 140,004 $ 100,000 $ 40,004 40.0 %",
    ]
    return [dict(id=f"r{i}", doc_id="sample", page=8, text=t) for i, t in enumerate(lines)]


class RevenueTests(unittest.TestCase):
    def test_signed_bridge_and_mix_keep_sources(self):
        bridge, mix = revenue_cases(disclosure())
        self.assertEqual([bridge["operator"], mix["operator"]], ["bridge", "mix"])
        self.assertEqual([r["value"] for r in bridge["rows"]],
                         ["30.0", "-10.0", "20.004", "0.004", "0.1005"])
        self.assertIn("USD +4,000 is within", bridge["claim"])
        self.assertNotIn("r6", bridge["evidence_ids"])
        self.assertEqual([r["value"] for r in mix["rows"]], ["70.00", "80.00"])
        self.assertEqual(mix["rows"][1]["denominator"], 1250)
        self.assertIn("+10.00 percentage points", mix["claim"])
        for case in [bridge, mix]:
            self.assertTrue(all(c["status"] == "PASS" for c in case["checks"]))
            self.assertTrue(all(f["record_id"] in case["evidence_ids"] for f in case["facts"]))

    def test_true_discrepancy_is_reportable(self):
        rows = disclosure()
        rows[4]["text"] = rows[4]["text"].replace("10.0", "12.0")
        bridge, _ = revenue_cases(rows)
        self.assertEqual(bridge["rows"][3]["value"], "2.004")
        self.assertIn("outside", bridge["claim"])
        self.assertTrue(all(c["status"] == "PASS" for c in bridge["checks"]))

    def test_negative_change_and_scale(self):
        rows = disclosure()
        rows[2]["text"] = "Factory-built housing $ 80,000 $ 100,004 $ (20,004) (20.0) %"
        rows[4]["text"] = rows[4]["text"].replace("higher", "lower").replace(
            "lower average", "higher average").replace("30.0 million", "30,000 thousand")
        bridge, _ = revenue_cases(rows)
        self.assertEqual([r["value"] for r in bridge["rows"]],
                         ["-30.000", "10.0", "-20.004", "-0.004", "0.051"])

    def test_unknown_or_ambiguous_evidence_holds_bridge(self):
        for mutation in ("unsigned", "other page", "other doc", "different scope",
                         "missing scale", "missing note", "ambiguous"):
            with self.subTest(mutation=mutation):
                rows = disclosure()
                if mutation == "unsigned":
                    rows[4]["text"] = rows[4]["text"].replace("lower ", "")
                elif mutation == "other page":
                    rows[4]["page"] += 1
                elif mutation == "other doc":
                    rows[4]["doc_id"] = "other"
                elif mutation == "different scope":
                    rows[4]["text"] = rows[4]["text"].replace("factory-built housing", "lending")
                elif mutation == "missing scale":
                    rows[0]["text"] = rows[0]["text"].replace("thousands", "units")
                elif mutation == "missing note":
                    del rows[4]
                elif mutation == "ambiguous":
                    rows.append(dict(rows[4], id="another_note"))
                bridge, _ = revenue_cases(rows)
                self.assertEqual(bridge["rows"], [])
                self.assertIn("UNKNOWN", [c["status"] for c in bridge["checks"]])

    def test_wrong_change_and_consolidated_substitute(self):
        rows = disclosure()
        rows[2]["text"] = rows[2]["text"].replace("20,004", "40,004")
        bridge, _ = revenue_cases(rows)
        self.assertFalse(bridge["rows"])
        self.assertIn("FAIL", [c["status"] for c in bridge["checks"]])
        rows[2]["text"] = rows[6]["text"]
        self.assertEqual(revenue_cases(rows), [])

    def test_mismatched_period_bad_count_or_zero_not_a_share(self):
        for key, replacement in [("2023", "2024"), ("250 Retail", "251 Retail"),
                                 ("1,000 homes Wholesale and 250", "0 homes Wholesale and 0")]:
            with self.subTest(key=key):
                rows = disclosure()
                rows[5]["text"] = rows[5]["text"].replace(key, replacement)
                if replacement.startswith("0"):
                    rows[3]["text"] = rows[3]["text"].replace("1,250", "0")
                bridge, mix = revenue_cases(rows)
                self.assertTrue(bridge["rows"])
                self.assertFalse(mix["rows"])
                self.assertIn("FAIL", [c["status"] for c in mix["checks"]])

    def test_repeat_citation_on_another_page_cannot_change_accounting(self):
        rows = disclosure()
        repeat = [dict(rows[2], id="other_page", page=17)]
        self.assertEqual(revenue_cases(rows + repeat), revenue_cases(rows))
