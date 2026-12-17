"""Small independent examples for the two strict housing layouts."""
import unittest

from echoinsight.civitas.housing import housing_cases


def records(items):
    return [
        dict(id=f"r{i}", doc_id="example", page=1, text=" ".join(item), cells=item)
        if isinstance(item, list) else dict(id=f"r{i}", doc_id="example", page=1, text=item)
        for i, item in enumerate(items)
    ]


def rental():
    years = ["2023", "2022"]
    date = "Year Ended June 30,"
    return records([
        "Rental Homes/Units Closed and Revenue", date,
        "Homes/Units Closed Rental Revenue (In millions) Average Selling Price", "% % %",
        (years + ["Change"]) * 3,
        ["Single-family...", "2", "2", "0%", "$1,050.0", "992.0", "6%", "$525", "$496", "6%"],
        ["Multi-family...", "1", "1", "0%", "8.1", "6.4", "27%", "$8.1", "$6.4", "27%"],
        ["3", "3", "0%", "$1,058.1", "$998.4", "6%", "$353", "$333", "6%"],
        date, years, "(In millions)", "Revenues",
        ["Single-family rental...", "1,050.0", "992.0"],
        ["Multi-family rental and other ...", "9.8", "7.4"],
        ["Total revenues...", "1,059.8", "999.4"],
    ])


def survey():
    content = []
    for group, rate in [("Replacement", "12%"), ("Nonreplacement", "-")]:
        note = "Respondents with a maintenance issue within the past year. One option is not shown here."
        if rate == "-":
            note += " Quincy Corridor nonreplacement unit responses are suppressed due to small respondent size (N = 6)."
        content.extend([
            f"Table 6-B. Time to Complete Emergency Repairs by Site and Unit Type for {group} Units (2020)",
            "Eastern Iberville- Quincy", "Woodlawn Yesler", "Response Bayview Tremé Corridor",
            "(N = 32) (N = 38)", "(N = 50) (N = 27) (N = 6)",
            "Less than a week", "1–4 weeks", ["More than 4 weeks", "8%", "24%", rate, "0%", "5%"],
            note + " Source: Test (2020)",
        ])
    return records(content)


class HousingCases(unittest.TestCase):
    def test_different_revenue_scopes_and_period(self):
        data = rental()
        case, = housing_cases(data)
        self.assertEqual([r["value"] for r in case["rows"]], ["1058.1", "1059.8", "1.7"])
        self.assertEqual(case["facts"][0]["period"], "June 30, 2023")
        self.assertEqual(case["facts"][2]["record_id"], "r7")
        self.assertEqual(case["facts"][-1]["record_id"], "r14")
        self.assertTrue(all(f["record_id"] in case["evidence_ids"] for f in case["facts"]))

    def test_rental_rejects_wrong_period_unit_scope_or_value(self):
        for row, col, change in [(9, 0, "2024"), (10, None, "(In thousands)"),
                                 (13, 0, "Multi-family rental"), (14, 1, "1,059.9"),
                                 (5, 4, "(1,050.0)")]:
            data = rental()
            if col is None:
                data[row]["text"] = change
            else:
                data[row]["cells"][col] = change
            self.assertEqual(housing_cases(data), [], change)

    def test_header_alignment_denominators_and_suppression(self):
        case, = housing_cases(survey())
        self.assertEqual(case["rows"][3], {"label": "Woodlawn · replacement (N=32)", "value": "0"})
        self.assertIn("N=6", case["rows"][7]["label"])
        self.assertIsNone(case["rows"][7]["value"])
        self.assertEqual(case["facts"][7]["record_id"], "r4")
        self.assertEqual(case["facts"][15]["record_id"], "r15")
        self.assertIn("r19", case["evidence_ids"])

    def test_suppression_requires_matching_footnote_and_layout(self):
        for index, text in [(19, "No note"), (15, "(N = 50) (N = 27) (N = 7)"),
                            (12, "Yesler Woodlawn")]:
            data = survey()
            data[index]["text"] = text
            self.assertEqual(housing_cases(data), [])
        data = survey()
        data[18]["cells"][3] = "0%"
        self.assertEqual(housing_cases(data), [])

    def test_never_merge_pages_or_reuse_ambiguous_headers(self):
        for data in (rental(), survey()):
            self.assertEqual(housing_cases(data + data), [])
            self.assertEqual(housing_cases(data + [dict(r, id="dup" + r["id"]) for r in data]), [])
            data[-1]["page"] = 2
            self.assertEqual(housing_cases(data), [])
