"""Pure numeric tools over authenticated, normalized facts from a single snapshot.

The planner only selects an operation and ordered fact IDs. A component link
must already exist in the snapshot. The tools make no claim that a selected set
of terms exhausts a total. Rounding comparisons are explicitly conditional.
"""
from __future__ import annotations

from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from hashlib import sha256
import json
import re


_SIGNATURES = {
    "lookup": (1, 1, "Read one observed value."),
    "compare": (2, 8, "Same metric at distinct dated periods, in display order."),
    "difference": (2, 2, "Same metric at distinct dated periods, first minus second."),
    "sum": (2, 8, "Signed components with a common explicit part_of, same period."),
    "ratio": (2, 2, "Two metrics in one period, numerator then positive denominator. Returns a ratio."),
    "share": (2, 2, "Part then positive total, same period. part_of must equal total metric. Returns %."),
    "reconcile": (3, 9, "Total then signed terms in one period, each part_of the total metric. "
                        "Reports residual and a conditional rounding allowance."),
}
TOOLS = {k: f"{lo} to {hi} facts. {desc} Require common entity, scope and base unit."
         for k, (lo, hi, desc) in _SIGNATURES.items()}
_NUMBER = re.compile(r"-?[0-9]{1,40}(?:\.[0-9]{1,32})?")
_PERCENT = {"%", "percent", "percentage"}
_PLACES = {"ratio": 6, "share": 4}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _identity(value):
    return " ".join(value.casefold().split())


def _source_numbers(fact):
    """Reparse original signed tokens when source occurrences accompany a fact."""
    if "occurrences" not in fact:
        return
    occurrences = fact["occurrences"]
    _require(isinstance(occurrences, list) and occurrences, "missing_source")
    steps = []
    for source in occurrences:
        _require(isinstance(source, dict) and source.get("record_id") in fact["evidence_ids"],
                 "missing_source")
        scale, raw, direction = source.get("scale"), source.get("raw"), source.get("direction")
        _require(type(scale) is int and 1 <= scale <= 10**12 and _text(raw) and len(raw) <= 64,
                 "invalid_source")
        number = re.sub(r"[\s$€£,%]", "", raw).replace("−", "-")
        if number.startswith("(") and number.endswith(")"):
            number = "-" + number[1:-1]
        _require(_NUMBER.fullmatch(number.removeprefix("+")), "invalid_source")
        _require(direction in ("as_printed", "positive", "negative"), "unknown_direction")
        if direction != "as_printed":
            _require(_text(source.get("cue")) and raw in source["cue"] and number[0].isdigit(),
                     "unsupported_direction")
        amount = Fraction(number) * scale * (-1 if direction == "negative" else 1)
        _require(amount == Fraction(fact["value"]), "source_value_mismatch")
        steps.append(Fraction(scale, 10 ** len(number.partition(".")[2])))
    _require(min(steps) == Fraction(fact["precision"]), "source_precision_mismatch")


def _validate(tool, facts):
    _require(type(tool) is str and tool in _SIGNATURES, "unknown_tool")
    lo, hi, _ = _SIGNATURES[tool]
    _require(isinstance(facts, list) and lo <= len(facts) <= hi, "wrong_arity")
    for f in facts:
        _require(isinstance(f, dict), "invalid_fact")
        _require(f.get("status") == "observed", "unavailable_fact")
        for k in ("id", "metric", "scope", "unit", "period", "entity", "record_id"):
            _require(_text(f.get(k)), "incomplete_binding")
        refs = f.get("evidence_ids")
        _require(isinstance(refs, list) and f["record_id"] in refs and all(map(_text, refs)),
                 "missing_source")
        for k in ("value", "precision"):
            _require(_text(f.get(k)) and _NUMBER.fullmatch(f[k]), "invalid_decimal")
        _source_numbers(f)
        precision = Decimal(f["precision"])
        _require(precision >= 0, "invalid_precision")
        if precision:
            # A rounded source must land on its own display grid.
            _require(Fraction(f["value"]) % Fraction(precision) == 0, "inconsistent_precision")
        _require(_identity(f["unit"]) not in {"unknown", "missing", "n/a", "?"}, "unknown_unit")
    first = facts[0]
    _require(len({f["id"] for f in facts}) == len(facts), "duplicate_fact")
    for key in ("doc_id", "entity", "scope", "unit"):
        _require(all(f.get(key) == first.get(key) for f in facts), "incompatible_" + key)
    periods = {_identity(f["period"]) for f in facts}
    metrics = {_identity(f["metric"]) for f in facts}
    if tool in {"compare", "difference"}:
        _require(len(metrics) == 1, "incompatible_metric")
        _require(len(periods) == len(facts) and not periods & {"undated", "unknown", "n/a"},
                 "incompatible_period")
    else:
        _require(len(periods) == 1, "incompatible_period")
        _require(len(metrics) == len(facts), "duplicate_measure")
    if tool in {"sum", "share", "reconcile"}:
        unit = _identity(first["unit"])
        _require(unit not in _PERCENT | {"ratio", "fraction", "percentage points"}
                 and "/" not in unit and " per " not in unit, "nonadditive_unit")
        if tool == "sum":
            parent, parts = first.get("part_of"), facts
        else:
            total, parts = (facts[1], facts[:1]) if tool == "share" else (first, facts[1:])
            parent = total["metric"]
            _require(total.get("part_of") not in [f["metric"] for f in parts], "cyclic_membership")
        _require(_text(parent) and _identity(parent) not in {"unknown", "missing", "n/a", "?"}
                 and all(f.get("part_of") == parent and _identity(parent) != _identity(f["metric"])
                         for f in parts), "unverified_membership")
    if tool in _PLACES:
        numerator, denominator = (Decimal(f["value"]) for f in facts)
        _require(denominator > 0, "nonpositive_denominator")
        if tool == "share":
            _require(0 <= numerator <= denominator, "invalid_share")


def _encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _fmt(value):
    return format(value, "f") if value else "0"


def _display(value):
    raw = _fmt(value)
    return raw.rstrip("0").rstrip(".") if "." in raw else raw


def _view(tool, facts, values, derived, assessment):
    """Bind labels, values, scale and chart eligibility to the same ordered inputs."""
    first = facts[0]
    unit = first["unit"]
    rows = [dict(label=f"{f['metric']} · {f['period']}", value=v, plot=(tool != "reconcile" or i > 0))
            for i, (f, v) in enumerate(zip(facts, values))]
    if tool == "difference":
        if _identity(unit) in _PERCENT:
            unit = "percentage points"
        label = f"{first['metric']} · {first['period']} less {facts[1]['period']}"
        rows = [dict(label=label, value=derived[0])]
    elif tool == "sum":
        rows.append(dict(label="Sum of selected terms", value=derived[0], plot=False))
    elif tool in _PLACES:
        unit = "%" if tool == "share" else "ratio"
        label = f"{first['metric']} / {facts[1]['metric']} · {first['period']}"
        rows = [dict(label=label, value=derived[0], numerator=values[0], denominator=values[1])]
    elif tool == "reconcile":
        rows.extend([dict(label="Reported total less selected terms", value=derived[0], plot=False),
                     dict(label="Allowance if rounded to nearest", value=derived[1], plot=False)])
    return dict(operator=tool, rows=rows, unit=unit, assessment=assessment,
                fact_ids=[f["id"] for f in facts],
                evidence_ids=list(dict.fromkeys(r for f in facts for r in f["evidence_ids"])),
                binding_sha256=sha256(_encode([tool, facts]).encode()).hexdigest(),
                checks=[dict(name=k, status="PASS") for k in
                        ("source_bindings", "compatible_scope", "numeric_integrity")])


def _assessment(residual, allowance):
    if not allowance:
        return "exact_match" if not residual else "discrepancy"
    return "within_if_nearest" if abs(residual) <= allowance else "outside_if_nearest"


def execute(tool: str, facts: list[dict]) -> dict:
    """Calculate in normalized base units. Any invalid prerequisite blocks the answer."""
    _validate(tool, facts)
    # Input lengths and arities are bounded so additions and differences are exact.
    with localcontext(Context(prec=160, rounding=ROUND_HALF_EVEN)):
        x = [Decimal(f["value"]) for f in facts]
        extra, assessment = [], None
        if tool == "sum":
            extra = [sum(x)]
        elif tool == "difference":
            extra = [x[0] - x[1]]
        elif tool in _PLACES:
            scale = 100 if tool == "share" else 1
            ratio = (scale * x[0] / x[1]).quantize(Decimal(1).scaleb(-_PLACES[tool]))
            _require(not x[0] or ratio != 0, "insufficient_display_precision")
            _require(tool != "share" or ratio != 100 or x[0] == x[1], "insufficient_display_precision")
            extra = [ratio]
        elif tool == "reconcile":
            residual = x[0] - sum(x[1:])
            allowance = sum(Decimal(f["precision"]) for f in facts) / 2
            extra = [residual, allowance]
            assessment = _assessment(residual, allowance)
        return _view(tool, facts, list(map(_fmt, x)), list(map(_display, extra)), assessment)


def verify(tool: str, facts: list[dict], result: dict) -> bool:
    """Recompute via exact rationals from the snapshot. Reject edits to the entire result."""
    try:
        _validate(tool, facts)
        values = [Fraction(f["value"]) for f in facts]
        extra, assessment = [], None
        if tool == "difference":
            extra = [values[0] - values[1]]
        elif tool == "sum":
            extra = [sum(values)]
        elif tool in _PLACES:
            ratio = values[0] / values[1] * (100 if tool == "share" else 1)
            quotient = round(ratio, _PLACES[tool])
            if (ratio and not quotient) or (tool == "share" and quotient == 100 and ratio != 100):
                return False
            extra = [quotient]
        elif tool == "reconcile":
            gap = values[0]
            for term in values[1:]:
                gap -= term
            half = sum(Fraction(f["precision"]) / 2 for f in facts)
            assessment = _assessment(gap, half)
            extra = [gap, half]
        # Rebuild the chart with the independently computed values and source labels.
        with localcontext(Context(prec=160)):
            derived = [_display(Decimal(f.numerator) / f.denominator) for f in extra]
            originals = [_fmt(Decimal(f["value"])) for f in facts]
            expected = _view(tool, facts, originals, derived, assessment)
            return _encode(expected) == _encode(result)
    except (ValueError, TypeError, ArithmeticError, KeyError, IndexError):
        return False
