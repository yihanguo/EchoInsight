"""Self-contained report. All document text and model output are untrusted."""
from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from html import escape


def _html(value):
    return escape(str(value), quote=True)


def _amount(raw):
    if raw is None:
        return None
    try:
        value = Decimal(str(raw))
    except InvalidOperation:
        return None
    return value if value.is_finite() and abs(value.adjusted()) <= 100 else None


def _results(rows, unit, chart):
    """Render one accessible table. Its decorative bars share the same exact values."""
    if not rows:
        return ""
    values = [_amount(r["value"]) for r in rows]
    numeric = [n for row, n in zip(rows, values) if n is not None and row.get("plot", True)]
    low, high = min([0, *numeric]), max([0, *numeric])
    if unit == "%" and low >= 0:
        high = 100
        chart = chart and all(n <= high for n in numeric)
    span = high - low
    chart = chart and span > 0 and bool(numeric)
    body = []
    for row, n in zip(rows, values):
        number = _html(row["value"]) if n is not None else "Unavailable"
        if n is not None and unit == "%":
            number += "%"
        if n is not None and "numerator" in row and "denominator" in row:
            number += f'<small>{_html(row["numerator"])} / {_html(row["denominator"])}</small>'
        bar = ""
        if chart:
            bar = '<td aria-hidden="true">'
            if n is not None and row.get("plot", True):
                zero = -100 * low / span
                left = 100 * (min(n, 0) - low) / span
                width = 100 * abs(n) / span
                color = "negative" if n < 0 else "positive"
                bar += (f'<div class="track"><i class="{color}" style="left:{left:.5f}%;'
                        f'width:{width:.5f}%"></i><b style="left:{zero:.5f}%"></b></div>')
            bar += "</td>"
        body.append(f'<tr><th scope="row">{_html(row["label"])}</th>{bar}<td>{number}</td></tr>')
    return (f'<table><caption>{_html(unit)}</caption><tbody>{"".join(body)}</tbody></table>')


def _sources(refs, records, documents):
    if not refs:
        return ""
    rows = []
    for rid in refs[:8]:
        row = records[rid]
        doc = documents[row["doc_id"]]
        location = ", ".join(map(str, row.get("bbox", [])))
        rows.append(f'<blockquote><strong>{_html(doc["name"])} · p. {_html(row["page"])}</strong>'
                    f'<p>{_html(row["text"])}</p><small>{_html(row["kind"])} · {_html(rid)}'
                    f' · PDF bounds [{_html(location)}]</small></blockquote>')
    note = f"First 8 of {len(refs)} excerpts" if len(refs) > 8 else f"Source excerpts ({len(refs)})"
    return f'<details><summary>{note}</summary>{"".join(rows)}</details>'


def _finding(index, finding, records, documents, features):
    refs = list(dict.fromkeys(finding["evidence_ids"]))
    visible = [key for key in refs if key in records and records[key]["doc_id"] in documents]
    names = [features[key]["name"].replace("_", " ") for key in finding["feature_ids"]
             if key in features]
    complete = bool(refs) and refs == visible and len(names) == len(finding["feature_ids"])
    released = finding["state"] == "SUPPORTED" and complete
    state = "Supported" if released else "Unresolved"
    title, claim, action = finding["title"], finding["claim"], finding["next_step"]
    if not complete and finding["state"] == "SUPPORTED":
        title = "Source link unavailable"
        claim = "The result was withheld because a required reference could not be resolved."
        action = "Check the record and feature IDs in this run."
    sources = list(dict.fromkeys(
        f'{documents[records[key]["doc_id"]]["name"]} · p. {records[key]["page"]}'
        for key in visible
    ))
    source_label = "  /  ".join(sources[:2])
    if len(sources) > 2:
        source_label += f" + {len(sources)-2} more"
    table = _results(finding["rows"], finding["unit"], finding["kind"] == "bars") if released else ""
    checks = "".join(f'<li>{_html(c["name"])} <b>{_html(c["status"])}</b></li>'
                     for c in finding["checks"])
    if checks:
        checks = f'<details><summary>Checks ({len(finding["checks"])})</summary><ul>{checks}</ul></details>'
    parent = finding.get("parent_id")
    link = f'<a href="#{_html(parent)}">Follow-up to {_html(parent)}</a>' if parent else ""
    operator = _html(finding.get("operator", ""))
    decision = _html(finding.get("decision", "")) if released else ""
    return f"""<article id="{_html(finding['id'])}">
<div class="row"><span class="label">Finding {index:02} · {_html(finding['id'])}</span>
<span class="badge {state.lower()}">{state}</span></div>
<h2>{_html(title)}</h2><small>{_html(source_label)} · {operator} {link}</small><p class="question">{_html(finding['question'])}</p>
<p>{_html(claim)}</p>{table}<small>{decision}</small>
<p class="next"><strong>Next step</strong> {_html(action)}</p>
<small>{_html(" · ".join(names))}</small>
{_sources(visible, records, documents)}{checks}</article>"""


def _trace(events):
    parts = []
    for i, event in enumerate(events):
        if 10 <= i < len(events) - 30:
            if i == 10:
                parts.append(f'<li>{len(events)-40} more events in trace.jsonl</li>')
            continue
        fields = {k: v for k, v in event.items() if k not in ("seq", "event", "elapsed_ms")}
        details = json.dumps(fields, ensure_ascii=False, default=str, sort_keys=True)
        if len(details) > 750:
            details = details[:750] + "…"
        parts.append(f'<li><b>#{_html(event.get("seq", i+1))} {_html(event["event"])}</b> '
                     f'{_html(event.get("elapsed_ms", "—"))} ms<code>{_html(details)}</code></li>')
    return (f'<details><summary>Execution trace ({len(events)})</summary>'
            f'<ol>{"".join(parts)}</ol></details>')


def render(manifest: dict, records: list[dict], catalog: list[dict],
           findings: list[dict], events: list[dict]) -> str:
    """Render a private snapshot with local source references and no network dependencies."""
    docs = {doc["doc_id"]: doc for doc in manifest["documents"]}
    by_id = {r["id"]: r for r in records}
    features = {f["id"]: f for f in catalog}
    if (len(docs), len(by_id), len(features)) != (len(manifest["documents"]), len(records), len(catalog)):
        raise ValueError("Duplicate report identifier")
    parts = [_finding(i, row, by_id, docs, features) for i, row in enumerate(findings, 1)]
    if not parts:
        parts = ['<article><h2>No findings</h2><p>Inspect the source coverage and trace.</p></article>']
    files = "".join(f'<li>{_html(d["name"])} · {_html(d["processed_pages"])} of '
                    f'{_html(d["page_count"])} pages</li>' for d in docs.values())
    topics = "".join(f'<li><strong>{_html(f["name"].replace("_", " "))}</strong> '
                     f'{_html(f.get("description", ""))}<small>{len(f.get("support", []))} '
                     f'supporting records · {_html(f["id"])}</small></li>' for f in catalog)
    model = manifest.get("model") or "Unspecified model"
    mode = _html(manifest.get("mode", ""))
    quality = f"{manifest.get('gaps', 0)} feature gaps · {manifest.get('facts', 0)} typed facts"
    totals = " &nbsp; / &nbsp; ".join(
        f'{len(values):,} {label}{"s" if len(values) != 1 else ""}'
        for values, label in ((docs, "document"), (records, "record"),
                              (catalog, "feature"), (findings, "finding"))
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>EchoInsight · Evidence brief</title><style>{_CSS}</style></head>
<body><header><div class="row"><strong>EchoInsight</strong><span class="label">Civitas · {mode} · {_html(manifest['status'])}</span></div>
<h1>Evidence brief</h1><p>{totals}</p><p>{_html(quality)}</p></header>
<main>{"".join(parts)}<aside><h2>Run details</h2>
<small>{_html(manifest['run_id'])} · {_html(manifest['provider'])} · {_html(model)}</small>
<details open><summary>Documents ({len(docs)})</summary><ul>{files}</ul></details>
<details><summary>Feature catalog ({len(features)})</summary><ul>{topics}</ul></details>
{_trace(events)}</aside><footer>Private report · Includes source excerpts. Keep with the original run.</footer></main>
</body></html>"""


_CSS = """
*{box-sizing:border-box}
body{margin:0;background:#f3f5f1;color:#183532;font:16px/1.55 system-ui,sans-serif;overflow-wrap:anywhere}
header{background:#113c39;color:white;padding:26px max(5%,(100% - 880px)/2) 22px;border-top:5px solid #71ceb2}
.row{display:flex;align-items:center;justify-content:space-between;gap:12px}
header strong{font-size:20px}header p,header .label{color:#bde4d8;margin-bottom:4px}
h1,h2{font:normal 44px/1.14 Georgia,serif;margin:32px 0 12px;letter-spacing:-.02em}
h2{font-size:29px;margin:18px 0 8px}p{margin:10px 0}
main{margin:24px auto;width:min(90%,880px)}
article,aside{background:white;border:1px solid #d4ded8;border-radius:12px;padding:clamp(16px,4vw,32px);margin-bottom:20px}
.label,caption,.badge{font-size:12px;font-weight:650;text-transform:uppercase;letter-spacing:.08em}
.label,small,caption,.question,footer{color:#49645e}
.badge{border-radius:22px;padding:5px 12px;flex:none}
.supported{background:#d9f1e6;color:#145a45}.unresolved{background:#fff0d6;color:#854b0b}
.next{border-left:3px solid #317b65;background:#f1f7f4;padding:12px 16px;margin:18px 0}
.next strong{padding-right:.6em}small{display:block;font-size:13px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;margin:24px 0}
th,td{border-top:1px solid #dbe3de;padding:11px 0}
th,caption{text-align:left}caption{padding-bottom:8px}th{font-weight:500;width:33%}
td:last-child{text-align:right;font-weight:650;width:22%}
.track{position:relative;height:14px;background:#eff3f1;margin:0 14px}
.track i,.track b{position:absolute;height:100%}.track b{height:160%;top:-30%;border-left:1px solid #335852}
.positive{background:#147860}.negative{background:#bb5036}
details{border-top:1px solid #dde4df;margin-top:14px;padding-top:12px;font-size:14px}
summary{font-weight:650;cursor:pointer;color:#225e52}summary:focus-visible{outline:2px solid}
blockquote{margin:16px 0;background:#f5f6f2;padding:15px}ul,ol{list-style:none;padding:0}
li{margin:8px 0}code{display:block;font-size:12px;color:#47605a}aside h2{margin-top:0}
footer{text-align:center;font-size:13px;padding:8px 0 24px}
@media(max-width:560px){h1{font-size:36px}h2{font-size:25px}table{font-size:13px}.label,.badge{font-size:10px}
.track{margin:0 8px}td:last-child{width:29%}}
@media print{body{background:white}header{color:#183532;background:white}header p,header .label{color:#49645e}
tr,.next,blockquote{break-inside:avoid}.track,.badge{print-color-adjust:exact}}
"""
