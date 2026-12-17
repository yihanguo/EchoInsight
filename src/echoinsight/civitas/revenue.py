"""Typed operations for a two-period housing segment revenue disclosure.

Only use the aligned table and its accompanying notes on the same page.
Unsupported layouts stay unresolved. All computations use source precision.
"""
from __future__ import annotations

from collections import defaultdict
from decimal import Decimal as D
import re

_SCOPE = "Factory-built housing"
_COUNT = r"(\d{1,3}(?:,\d{3}){1,4}|\d{1,15})"
_AMOUNT = r"(?:\d{1,3}(?:,\d{3}){1,4}|\d{1,15})(?:\.\d{1,6})?"
_CELL = rf"\$?\s*(\({_AMOUNT}\)|[+\-−]?{_AMOUNT})"
_SCALE = {"thousand": D("0.001"), "million": D("1"), "billion": D("1000")}
_HOUSING = r"^factory[- ]built housing\s+"
_CHANNELS = re.compile(
    rf"\bfor fiscal (\d{{4}}),?\s+we sold {_COUNT} homes wholesale and {_COUNT} "
    rf"(?:homes )?retail versus {_COUNT} homes wholesale and {_COUNT} "
    r"(?:homes )?retail in the prior year\b", re.I,
)


def _clean(text):
    return " ".join(text.replace("|", " ").split())


def _one(rows, pattern):
    hits = [r for r in rows if re.search(pattern, _clean(r["text"]), re.I)]
    return hits[0] if len(hits) == 1 else None


def _number(raw):
    return D(raw.replace(",", "").replace("(", "-").replace(")", "").replace("−", "-"))


def _check(name, valid):
    return {"name": name, "status": "UNKNOWN" if valid is None else "PASS" if valid else "FAIL"}


def _fact(role, value, unit, row, period, raw):
    return dict(role=role, value=str(value), unit=unit, record_id=row["id"],
                period=period, scope=_SCOPE, raw=raw)


def _case(operator, question, title, unit, evidence, checks, facts):
    return dict(operator=operator, question=question, title=title, unit=unit,
                evidence_ids=list(dict.fromkeys(r["id"] for r in evidence if r)),
                checks=checks, facts=facts, rows=[],
                claim="The disclosure does not pass all required checks for this comparison.",
                next_step="Inspect the cited rows and the missing or inconsistent inputs.")


def _contribution(text, role):
    subject = "home sales volume" if role == "volume" else r"average selling prices?"
    matches = re.findall(
        rf"\b(higher|lower|increased|decreased)\s+{subject}\s+of\s+\$\s*"
        rf"({_AMOUNT})\s+(thousand|million|billion)\b", text, re.I,
    )
    if len(matches) != 1:
        return None
    direction, raw, scale = matches[0]
    value = _number(raw)
    factor = _SCALE[scale.lower()]
    step = D(1).scaleb(value.as_tuple().exponent) * factor
    sign = -1 if direction.lower() in ("lower", "decreased") else 1
    return value * sign * factor, step, f"{direction} {raw} {scale}"


def _bridge(page, segment, heading, header, years):
    unit = "USD millions"
    note = _one(page, r"\bfactory[- ]built housing segment\b.*\bnet revenue\b.*\b(?:volume|prices?)\b")
    table = re.match(_HOUSING + rf"{_CELL}\s+{_CELL}\s+{_CELL}(?:\s+[-+().,\d]+\s*%)?$",
                     _clean(segment["text"]), re.I)
    scale = re.search(r"\$\s+in\s+(thousand|million|billion)s?\b", header["text"], re.I) if header else None
    checks = [_check("Segment and dated revenue columns", True if heading and years else None),
              _check("USD scale and three source amounts", True if scale and table else None)]
    facts = []
    case = _case("bridge", "Do the disclosed volume and price effects explain the segment revenue change?",
                 "Factory-built housing revenue", unit, [header, heading, segment, note], checks, facts)
    if not (years and heading and scale and table):
        return case
    current, prior = years
    period = f"FY{current} vs FY{prior}"
    factor = _SCALE[scale[1].lower()]
    values = [_number(raw) for raw in table.groups()]
    change_step = D(1).scaleb(values[2].as_tuple().exponent) * factor
    for role, raw, value, year in zip(("current", "prior", "change"), table.groups(), values,
                                      (f"FY{current}", f"FY{prior}", period)):
        facts.append(_fact(role, value * factor, unit, segment, year, raw))
    movement = (values[0] - values[1]) * factor
    change = values[2] * factor
    checks.append(_check("Segment balances tie to reported movement", movement == change))
    effects = {}
    for role in ("volume", "price"):
        item = _contribution(_clean(note["text"]), role) if note else None
        checks.append(_check(f"Signed {role} contribution", True if item else None))
        if item:
            effects[role] = item
            facts.append(_fact(role, item[0], unit, note, period, item[2]))
    if movement != change or len(effects) != 2:
        case["next_step"] = "Verify the segment movement and retrieve both signed management contributions."
        return case
    volume, price = effects["volume"][0], effects["price"][0]
    residual = change - (volume + price)
    allowance = (change_step + effects["volume"][1] + effects["price"][1]) / 2
    within = abs(residual) <= allowance
    checks.append(_check("Residual agrees with both balances", movement - price - volume == residual))
    case["rows"] = [
        {"label": "Volume effect", "value": str(volume)},
        {"label": "Price effect", "value": str(price)},
        {"label": "Reported change", "value": str(change), "plot": False},
        {"label": "Residual", "value": str(residual), "plot": False},
        {"label": "Rounding allowance", "value": str(allowance), "plot": False},
    ]
    outcome = "within" if within else "outside"
    case["claim"] = (
        f"{period}, management attributed USD {volume:+,f}m to volume and USD {price:+,f}m "
        f"to price. The residual of USD {(residual * 10**6).normalize():+,f} is {outcome} the rounding "
        "allowance, assuming rounding to the nearest displayed unit."
    )
    case["next_step"] = ("Check whether the channel mix changed before interpreting the price effect."
                         if within else "Request a reconciliation of the unexplained difference.")
    return case


def _mix(page, segment, header, years):
    totals = _one(page, r"^total homes sold\b")
    note = _one(page, r"\bhomes wholesale\b.*\bretail\b")
    if not totals and not note:
        return None
    counts = re.match(rf"^total homes sold {_COUNT} {_COUNT}(?:\s|$)", _clean(totals["text"]), re.I) if totals else None
    channels = _CHANNELS.search(_clean(note["text"])) if note else None
    checks = [_check("Dated wholesale and retail counts", True if years and channels else None),
              _check("Total homes sold for both years", True if counts else None)]
    facts = []
    case = _case("mix", "How did wholesale share of homes sold change?",
                 "Wholesale share of homes sold", "%", [header, segment, totals, note], checks, facts)
    if not (years and channels and counts):
        return case
    checks.append(_check("Current fiscal year matches the table", channels[1] == years[0]))
    if channels[1] != years[0]:
        return case
    observations = []
    for i, year in enumerate(years):
        raw = (channels[2 + 2*i], channels[3 + 2*i], counts[i + 1])
        wholesale, retail, total = (int(v.replace(",", "")) for v in raw)
        period = f"FY{year}"
        for role, token, value in zip(("wholesale", "retail", "total"), raw, (wholesale, retail, total)):
            facts.append(_fact(role, value, "homes", totals if role == "total" else note, period, token))
        checks.append(_check(f"{period} channels sum to a positive total", total > 0 and wholesale + retail == total))
        observations.append((period, wholesale, total))
    if any(c["status"] != "PASS" for c in checks):
        return case
    shares = []
    for period, wholesale, total in reversed(observations):
        share = D(100) * wholesale / total
        shares.append(share)
        case["rows"].append(dict(label=period, numerator=wholesale, denominator=total, value=f"{share:.2f}"))
    case["claim"] = (f"Wholesale share changed by {shares[1] - shares[0]:+.2f} percentage points between "
                     f"FY{years[1]} and FY{years[0]}. This does not quantify the effect on revenue per home.")
    case["next_step"] = "Compare revenue per home by channel before attributing a price movement to mix."
    return case


def revenue_cases(records):
    """Find a segment bridge and channel comparison without binding by page or issuer."""
    groups = defaultdict(list)
    for row in records:
        groups[row["doc_id"], row["page"]].append(row)
    cases = []
    for page in groups.values():
        segment = _one(page, _HOUSING + r"[$(\d]")
        heading = _one(page, r"^net revenue\s*:$")
        if not segment or not heading:
            continue
        header = _one(page, r"\b(?:19|20)\d\d\b.*\b(?:19|20)\d\d\b.*\bchange\b")
        years = re.findall(r"\b(?:19|20)\d\d\b", header["text"]) if header else []
        if len(years) != 2 or int(years[0]) != int(years[1]) + 1:
            years = None
        cases.append(_bridge(page, segment, heading, header, years))
        mix = _mix(page, segment, header, years)
        if mix:
            cases.append(mix)
    return cases
