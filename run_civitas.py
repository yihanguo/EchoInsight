"""Process each PDF with an explicit model API, or replay a private recorded run."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

import pdfplumber

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from echoinsight.analytics import analyze_run, digest
from echoinsight.civitas.discovery import run_records
from echoinsight.civitas.facts import extract_facts
from echoinsight.civitas.ingest import ingest
from echoinsight.civitas.providers import PROVIDERS, ProviderError, make_model
from echoinsight.civitas.report import render
from echoinsight.civitas.trace import CallLimit, CallLog, ReplayError


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("x", encoding="utf-8") as stream:
        if path.suffix == ".jsonl":
            for row in data:
                stream.write(_json(row) + "\n")
        elif path.suffix == ".json":
            stream.write(_json(data) + "\n")
        else:
            stream.write(data)
    tmp.replace(path)


def _hashes(root):
    result = {}
    for file in sorted(root.rglob("*")):
        if file.is_file() and file.suffix != ".tmp":
            h = hashlib.sha256()
            with file.open("rb") as stream:
                for block in iter(lambda: stream.read(65536), b""):
                    h.update(block)
            result[file.relative_to(root).as_posix()] = h.hexdigest()
    return result


def _source(directory, path, out, pages, ocr, manifest, emit):
    doc = ingest(path, out, emit, pages=pages, ocr=ocr)
    records, info = doc.pop("records"), doc.pop("pages")
    doc.update(name=path.name, processed_pages=len(info),
               methods=dict(Counter(r["method"] for r in info)),
               page_status=dict(Counter(r["status"] for r in info)))
    manifest["documents"].append(doc)
    emit("ingest.complete", **doc, records=len(records))
    snapshot = directory / "snapshot"
    snapshot.mkdir()
    exceptions = [r for r in info if r["status"] != "ok"]
    _save(snapshot / "pages.jsonl", info)
    _save(snapshot / "exceptions.jsonl", exceptions)
    _save(snapshot / "blocks.jsonl", records)
    # Preserve physical IDs for joins. Carry nearby headers as context, never
    # as the record's own supporting excerpt.
    headers = []
    last = None
    for r in records:
        if r["page"] != last:
            last, headers = r["page"], []
        if r["kind"] == "table_row":
            r["header"] = " | ".join(headers[-3:])[:400]
        if len(r["text"]) < 180 and (r["kind"] == "text"
                or not any(ch.isdigit() for ch in r["text"][:10]) and
                (not any(ch.isdigit() for ch in r["text"]) or "year" in r["text"].lower())):
            headers.append(r["text"])
        r.update(cohort=doc["doc_id"], parent_id=r["id"])
    _save(snapshot / "records.jsonl", records)
    return doc, records, snapshot, exceptions


def run(path, out, *, provider, model_id=None, pages=None, ocr="auto", max_features=10,
        sample_size=16, seed=0, objective=None, record_calls=False, max_calls=None,
        replay_from=None, resume_from=None, verbose=False):
    path, out = Path(path), Path(out)
    if provider not in PROVIDERS or (replay_from and resume_from):
        raise ValueError("Choose one API route and at most one replay or resume source")
    mode = "replay" if replay_from else "resume" if resume_from else "live"
    previous = Path(replay_from or resume_from) if replay_from or resume_from else None
    run_id = uuid.uuid4().hex
    directory = out / run_id
    directory.mkdir(mode=0o700, parents=True)
    if verbose:
        print(f"Run directory: {directory.resolve()}", file=sys.stderr, flush=True)
    events, start, model = [], time.monotonic(), None
    config = dict(page_selection=pages, ocr=ocr, sample_size=sample_size, max_features=max_features,
                  seed=seed, objective=objective, profile="pdf-2", pdfplumber=pdfplumber.__version__)
    manifest = dict(version=2, run_id=run_id, started=_utc(), documents=[], mode=mode,
                    provider=provider, model=None, status="running", max_calls=max_calls,
                    record_calls=record_calls, config=config)
    with (directory / "trace.jsonl").open("x", encoding="utf-8") as stream:
        def emit(event, **fields):
            if "elapsed_ms" in fields:
                fields["call_ms"] = fields.pop("elapsed_ms")
            entry = dict(fields, seq=len(events) + 1, event=event, run_id=run_id, at=_utc(),
                         elapsed_ms=round((time.monotonic() - start) * 1000))
            stream.write(_json(entry) + "\n")
            stream.flush()
            events.append(entry)
            if verbose and event in ("call.start", "analytics.final", "ingest.complete"):
                print(f"[{entry['seq']}] {event} {fields.get('stage', '')} "
                      f"{fields.get('state', '')}", file=sys.stderr, flush=True)

        emit("run.start", source=path.name, provider=provider, mode=mode, config_sha256=digest(config))
        try:
            if not 1 <= max_features <= 32 or not 1 <= sample_size <= 10000:
                raise ValueError("Choose 1-32 features and 1-10000 sample records")
            client = None if mode == "replay" else make_model(provider, model_id, emit)
            doc, records, snap, exceptions = _source(directory, path, out, pages, ocr, manifest, emit)
            if previous:
                old = json.loads((previous / "run.json").read_text(encoding="utf-8"))
                if (old["provider"] != provider or old["config"] != config or old["source"] != doc["sha256"]
                        or (client is not None and old["model"] != client.model_id)
                        or (model_id and model_id != old["model_arg"])):
                    raise ReplayError("Previous run must match source, settings and model")
                manifest["previous_run"] = old["run_id"]
                model_id = old["model_arg"]
            resolved = old["model"] if mode == "replay" else client.model_id
            manifest["model"] = resolved
            _save(directory / "run.json", dict(run_id=run_id, provider=provider, model=resolved,
                  model_arg=model_id, config=config, source=doc["sha256"]))
            model = CallLog(client, provider, directory, emit, mode=mode, previous=previous,
                            record_calls=record_calls, max_calls=max_calls, model_id=resolved)
            disc = run_records(records, model, emit, max_features=max_features, sample_size=sample_size,
                               seed=seed)
            for key in ("candidates", "decisions", "gaps", "sample_map"):
                _save(snap / (key + ".jsonl"), disc[key])
            _save(snap / "catalog.json", disc["catalog"])
            facts = extract_facts(records, model, emit)
            _save(snap / "facts.jsonl", facts)
            hashes = _hashes(snap)
            frozen = dict(status="frozen", snapshot_id=digest(hashes), sha256=hashes,
                          doc_id=doc["doc_id"], source=doc["sha256"], catalog_digest=digest(disc["catalog"]))
            _save(snap / "manifest.json", frozen)
            emit("snapshot.freeze", snapshot_id=frozen["snapshot_id"], catalog_digest=frozen["catalog_digest"])
            analysis = analyze_run(snap / "manifest.json", objective, mode, model=model, emit=emit)
            for k, data in analysis.items():
                _save(directory / (k + (".json" if k in ("profile", "criteria") else ".jsonl")), data)
            findings = analysis["findings"]
            manifest.update(snapshot_id=frozen["snapshot_id"], records=len(records), facts=len(facts),
                            features=len(disc["catalog"]), gaps=len(disc["gaps"]),
                            findings=dict(Counter(f["state"] for f in findings)),
                            status="partial" if exceptions or not records else "complete")
            emit("report.render", status=manifest["status"], findings=manifest["findings"])
            _save(directory / "report.html", render(manifest, records, disc["catalog"], findings, events))
            emit("run.finish", status=manifest["status"])
        except (Exception, KeyboardInterrupt) as exc:
            manifest.update(status="failed", error_type=type(exc).__name__)
            emit("run.error", error_type=type(exc).__name__)
            raise
        finally:
            usage = [e for e in events if e["event"] == "model.response"]
            counts = {k: sum(e.get(k) or 0 for e in usage) for k in ("input_tokens", "output_tokens")}
            manifest.update(finished=_utc(), event_count=len(events), calls=model.stats if model else {},
                            http_attempts=len(usage), reported_tokens=counts,
                            usage_missing=sum(e.get("input_tokens") is None or e.get("output_tokens") is None
                                              for e in usage), sha256=_hashes(directory))
            _save(directory / "manifest.json", manifest)
    return directory


def _pages(text):
    try:
        ids = set()
        for token in text.split(","):
            ends = [int(n) for n in token.split("-")]
            if not 1 <= len(ends) <= 2 or not 1 <= ends[0] <= ends[-1] <= 100000:
                raise ValueError
            ids.update(range(ends[0], ends[-1] + 1))
        return sorted(ids)
    except ValueError:
        raise argparse.ArgumentTypeError("Supply physical pages, e.g. 4,8-12") from None


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path, nargs="+")
    cli.add_argument("--out", type=Path, default=Path("results_civitas"))
    cli.add_argument("--pages", type=_pages, help="1-based physical pages. Default is every page.")
    cli.add_argument("--ocr", choices=("auto", "always", "never"), default="auto")
    cli.add_argument("--max-features", type=int, default=10)
    cli.add_argument("--sample-size", type=int, default=16)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--objective", help="Optional decision context for the analyst")
    cli.add_argument("--provider", choices=PROVIDERS, required=True)
    cli.add_argument("--model", dest="model_id")
    cli.add_argument("--max-calls", type=int, help="New logical API calls per PDF, excluding HTTP retries")
    cli.add_argument("--record-calls", action="store_true", help="Save private model requests and JSON replies")
    cache = cli.add_mutually_exclusive_group()
    cache.add_argument("--resume-from", type=Path, help="Use exact recorded calls, pay for misses")
    cache.add_argument("--replay-from", type=Path, help="Use recorded calls only, fail on a miss")
    opts = vars(cli.parse_args())
    pdfs = opts.pop("pdf")
    if len(pdfs) > 1 and (opts["resume_from"] or opts["replay_from"]):
        cli.error("Replay and resume take one PDF")
    failed = False
    for pdf in pdfs:
        try:
            print(run(pdf, verbose=True, **opts), flush=True)
        except Exception as exc:
            failed = True
            safe = isinstance(exc, (ProviderError, CallLimit, ReplayError)) or (
                isinstance(exc, ValueError) and str(exc).startswith(("Set ", "Invalid DASHSCOPE", "Choose ")))
            print(pdf.name, type(exc).__name__, str(exc) if safe else "Inspect the last trace event.",
                  file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
