import unittest

from echoinsight.civitas.report import render


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.manifest = dict(run_id="r1", provider="local", status="complete", model=None,
                             documents=[dict(doc_id="d", name="Annual report.pdf",
                                             processed_pages=1, page_count=100)])
        self.records = [dict(id="p", doc_id="d", page=40, kind="text",
                             bbox=[1, 2, 3, 4], text="Price <script>alert(1)</script>")]
        self.catalog = [dict(id="f", name="unit_prices", description="Price", support=["p"])]
        self.finding = dict(id="q", question="What changed?", state="SUPPORTED",
                            title="Contributions", claim="A verified result", next_step="Review.",
                            evidence_ids=["p"], feature_ids=["f"], rows=[
                                dict(label="A", value="75"), dict(label="B", value="-25"),
                                dict(label="Total", value="50", plot=False)],
                            kind="bars", unit="USD millions", checks=[dict(name="scope", status="PASS")])

    def page(self, events=None):
        return render(self.manifest, self.records, self.catalog, [self.finding], events or [])

    def test_signed_bars_and_sources(self):
        html = self.page()
        self.assertIn('class="positive" style="left:25.00000%;width:75.00000%', html)
        self.assertIn('class="negative" style="left:0.00000%;width:25.00000%', html)
        self.assertEqual(html.count('<b style="left:25.00000%'), 2)
        self.assertIn("Annual report.pdf · p. 40", html)
        self.assertIn("PDF bounds [1, 2, 3, 4]", html)
        self.assertIn("unit prices", html)
        self.assertIn('scope="row">Total', html)

    def test_suppressed_percent_and_zero(self):
        self.finding.update(unit="%", rows=[dict(label="a", value=None),
            dict(label="b", value="0"), dict(label="c", value="35", numerator=7, denominator=20)])
        html = self.page()
        self.assertEqual(html.count('class="track"'), 2)
        self.assertIn("Unavailable", html)
        self.assertIn("width:35.00000%", html)
        self.assertIn("7 / 20", html)
        self.finding["rows"][-1]["value"] = "135"
        self.assertNotIn('class="track"', self.page())

    def test_unresolved_and_missing_reference(self):
        self.finding["state"] = "UNRESOLVED"
        self.assertNotIn("<table>", self.page())
        self.finding.update(state="SUPPORTED", evidence_ids=["missing"])
        self.assertNotIn("A verified result", self.page())
        self.assertIn("Source link unavailable", self.page())

    def test_escape_trace_and_document_controlled_text(self):
        attack = '</style><script src="https://example.org"></script>'
        self.manifest["documents"][0]["name"] = self.finding["title"] = attack
        self.finding["rows"][0]["value"] = attack
        html = self.page([dict(event=attack, seq=i, details={"body": attack}) for i in range(50)])
        self.assertNotIn("<script", html)
        self.assertIn("&lt;script", html)
        self.assertIn("10 more events in trace.jsonl", html)
        self.assertIn("#49 ", html)

    def test_empty_and_duplicate(self):
        self.assertIn("No findings", render(self.manifest, [], [], [], []))
        self.records *= 2
        with self.assertRaises(ValueError):
            self.page()


if __name__ == "__main__":
    unittest.main()
