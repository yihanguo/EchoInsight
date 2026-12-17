"""Strict, page-local recognizers for two housing disclosure layouts."""
from __future__ import annotations

import re
from decimal import Decimal


def _fact(role, value, unit, record, period, scope):
    return dict(role=role, value=None if value is None else str(value), unit=unit,
                record_id=record["id"], period=period, scope=scope)


def _checks(*names):
    return [dict(name=name, status="PASS") for name in names]


def _money(cell):
    if len(cell) > 25 or not re.fullmatch(r"\$?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d", cell):
        raise ValueError("Unexpected monetary precision or sign")
    return Decimal(cell.lstrip("$").replace(",", ""))


def _rental(page):
    # Two adjacent tables. The later cost-of-sales block repeats the row names.
    pos, = [i for i, r in enumerate(page) if r["text"] == "Rental Homes/Units Closed and Revenue"]
    block = page[pos:pos + 15]
    text = [r["text"] for r in block]
    cells = [r.get("cells", []) for r in block]
    current, prior = cells[9]
    if not (text[1] == text[8] and re.fullmatch(r"Year Ended [A-Za-z]+ \d{1,2},", text[1])
            and text[2] == "Homes/Units Closed Rental Revenue (In millions) Average Selling Price"
            and text[3] == "% % %" and cells[4] == [current, prior, "Change"] * 3
            and all(re.fullmatch(r"\d{4}", year) for year in (current, prior))
            and int(current) > int(prior) and text[10].replace(" ", "") == "(Inmillions)"
            and text[11] == "Revenues"):
        return None
    lines = [5, 6, 7, 12, 13, 14]
    if [len(cells[i]) for i in lines] != [10, 10, 9, 3, 3, 3]:
        return None
    labels = [cells[i][0].rstrip(". ") for i in (5, 6, 12, 13, 14)]
    if labels != ["Single-family", "Multi-family", "Single-family rental",
                  "Multi-family rental and other", "Total revenues"]:
        return None
    # Verify both fiscal columns and the common row before comparing scopes.
    for offset in (0, 1):
        segment = [_money(cells[i][1 + offset]) for i in lines[3:]]
        closed = [_money(cells[i][-6 + offset]) for i in lines[:3]]
        if (closed[0] != segment[0] or sum(closed[:2]) != closed[2]
                or sum(segment[:2]) != segment[2]):
            return None
        if offset == 0:
            amounts = closed + segment
    period = text[1].removeprefix("Year Ended ") + " " + current
    unit = "USD millions"
    roles = ["single", "multi", "total", "single", "multi_and_other", "total"]
    facts = [_fact(role, n, unit, block[i], period, "closings" if i < 8 else "rental segment")
             for i, role, n in zip(lines, roles, amounts)]
    gap = amounts[5] - amounts[2]
    return dict(operator="rental_scope", unit=unit, facts=facts,
                question="Do closed-property revenues equal total rental segment revenues?",
                title=f"Rental revenue by reporting scope · {current}",
                claim=f"For the year ended {period}, segment revenue less closings was "
                      f"{gap:+} million USD. The segment includes a broader multi-family "
                      "rental and other line.",
                next_step="Use the closings table for property sales and the segment total for segment reporting.",
                rows=[dict(label="Rental closings", value=str(amounts[2])),
                      dict(label="Rental segment", value=str(amounts[5])),
                      dict(label="Segment less closings", value=str(gap), plot=False)],
                evidence_ids=[r["id"] for r in block if r["text"] != "% % %"],
                checks=_checks("Same fiscal period and units", "Both tables reconcile", "Common single-family amount"))


def _sample_sizes(record, count):
    match = re.fullmatch(" ".join([r"\(N = ([1-9]\d*)\)"] * count), record["text"])
    if not match:
        raise ValueError("Unknown sample size layout")
    return list(match.groups())


def _survey(page):
    # The first three column headings span two lines. The last two are higher
    # on the page than the first three denominators, so never flatten N values.
    rows, facts, refs, suppressed = [], [], [], []
    sites = ["Eastern Bayview", "Iberville-Tremé", "Quincy Corridor", "Woodlawn", "Yesler"]
    years = set()
    for group in ("Replacement", "Nonreplacement"):
        heading = rf"Table [\w.-]+ Time to Complete Emergency Repairs by Site and Unit Type for {group} Units \((\d{{4}})\)"
        idx, = [i for i, r in enumerate(page) if re.fullmatch(heading, r["text"])]
        b = page[idx:idx + 10]
        year = re.fullmatch(heading, b[0]["text"])[1]
        years.add(year)
        if [r["text"] for r in b[1:4]] != ["Eastern Iberville- Quincy", "Woodlawn Yesler",
                                           "Response Bayview Tremé Corridor"]:
            return None
        counts = _sample_sizes(b[5], 3) + _sample_sizes(b[4], 2)
        span = b[8]["cells"]
        footnote = b[9]["text"]
        if (len(span) != 6 or span[0] != "More than 4 weeks"
                or "maintenance issue within the past year" not in footnote
                or "not shown here" not in footnote or f"({year})" not in footnote):
            return None
        refs.extend(b[i]["id"] for i in (0, 1, 2, 3, 4, 5, 8, 9))
        masked = []
        for j, (site, n, raw) in enumerate(zip(sites, counts, span[1:])):
            scope = f"{site} · {group.lower()}"
            if raw == "-":
                masked.append(f"{site} {group.lower()} unit responses are suppressed due to small respondent size (N = {n}).")
                suppressed.append(scope)
                value = None
            elif re.fullmatch(r"(?:100|[1-9]?\d)%", raw):
                value = raw[:-1]
            else:
                return None
            rows.append(dict(label=f"{scope} (N={n})" + (" · suppressed" if value is None else ""),
                             value=value))
            facts.extend([_fact("over_four_weeks", value, "%", b[8], year, scope),
                          _fact("sample_size", n, "respondents", b[5 if j < 3 else 4], year, scope)])
        if (len(masked) != footnote.count("suppressed") or
                any(note not in footnote for note in masked)):
            return None
    if len(years) != 1 or not suppressed:
        return None
    return dict(operator="survey_cell", unit="%", rows=rows, facts=facts, evidence_ids=refs,
                question="What share reported emergency repairs taking over four weeks at each site?",
                title=f"Emergency repairs by site and unit type · {years.pop()}",
                claim="Among respondents reporting a maintenance issue in the past year, "
                      "the survey withholds the rate for " + ", ".join(suppressed) +
                      ". Reported zeroes are distinct from withheld results. One response option is omitted.",
                next_step="Keep site populations separate. Do not reconstruct withheld percentages.",
                checks=_checks("Site denominators bound", "Suppression matches footnote", "Same survey year"))


def housing_cases(records):
    """Return one finding per unambiguous layout, never joining pages or documents."""
    if len({r["doc_id"] for r in records}) != 1 or len({r["id"] for r in records}) != len(records):
        return []
    pages = {}
    for r in records:
        pages.setdefault((r["doc_id"], r["page"]), []).append(r)
    results = []
    for reader in (_rental, _survey):
        cases = []
        for page in pages.values():
            if any(r.get("method") == "ocr" for r in page):
                continue
            try:
                case = reader(page)
            except (IndexError, ValueError, KeyError):
                continue
            if case:
                cases.append(case)
        if len(cases) == 1:
            results.extend(cases)
    return results
