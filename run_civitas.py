"""Run the PDF workflow. Each PDF gets a new private directory and event log."""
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

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from echoinsight.civitas.analytics import analyze
from echoinsight.civitas.discovery import discover
from echoinsight.civitas.ingest import ingest
from echoinsight.civitas.providers import PROVIDERS, make_model
from echoinsight.civitas.report import render


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        if path.suffix == ".jsonl":
            for row in data:
                stream.write(_json(row) + "\n")
        elif path.suffix == ".json":
            stream.write(_json(data) + "\n")
        else:
            stream.write(data)


def _sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
        return digest.hexdigest()


def run(path, out, *, pages=None, ocr="auto", provider="local", model_id=None,
        max_features=10, sample_size=16, model_factory=make_model):
    path, out = Path(path), Path(out)
    run_id = uuid.uuid4().hex
    directory = out / run_id
    directory.mkdir(mode=0o700, parents=True)
    events, start = [], time.monotonic()
    manifest = dict(version=1, run_id=run_id, started=_utc(), documents=[],
                    provider=provider, model=None, status="running", ocr=ocr,
                    page_selection=pages, sample_size=sample_size, max_features=max_features)
    with (directory / "trace.jsonl").open("x", encoding="utf-8") as stream:
        def emit(event, **fields):
            if "elapsed_ms" in fields:
                fields["call_ms"] = fields.pop("elapsed_ms")
            entry = dict(fields, seq=len(events) + 1, event=event, run_id=run_id, at=_utc(),
                         elapsed_ms=round((time.monotonic() - start) * 1000))
            stream.write(_json(entry) + "\n")
            stream.flush()
            events.append(entry)

        emit("run.start", source=path.name, provider=provider, pages=pages, ocr=ocr,
             max_features=max_features, sample_size=sample_size)
        try:
            if max_features < 1 or sample_size < 1:
                raise ValueError("Sample size and feature budget must be positive")
            model = model_factory(provider, model_id, emit)
            manifest["model"] = model.model_id if model else None
            doc = ingest(path, out, emit, pages=pages, ocr=ocr)
            records = doc.pop("records")
            pages_info = doc.pop("pages")
            doc.update(name=path.name, processed_pages=len(pages_info),
                       methods=dict(Counter(r["method"] for r in pages_info)),
                       page_status=dict(Counter(r["status"] for r in pages_info)))
            manifest["documents"].append(doc)
            _save(directory / "pages.jsonl", pages_info)
            _save(directory / "records.jsonl", records)
            emit("ingest.complete", **doc, records=len(records))
            discovery = discover(records, model, emit, max_features=max_features,
                                 sample_size=sample_size)
            for key in ("candidates", "decisions", "gaps"):
                _save(directory / (key + ".jsonl"), discovery[key])
            _save(directory / "catalog.json", discovery["catalog"])
            analysis = analyze(records, discovery, model, emit)
            for key in ("facts", "questions", "findings"):
                _save(directory / (key + ".jsonl"), analysis[key])
            _save(directory / "focused.json", analysis["focused"])
            catalog = discovery["catalog"] + analysis["extra_features"]
            findings = analysis["findings"]
            manifest.update(records=len(records), mode=discovery["mode"], features=len(catalog),
                            document_features=len(discovery["catalog"]), gaps=len(discovery["gaps"]),
                            findings=dict(Counter(f["state"] for f in findings)),
                            status="partial" if any(p["status"] != "ok" for p in pages_info)
                            or not records else "complete")
            emit("report.render", status=manifest["status"], findings=manifest["findings"])
            _save(directory / "report.html", render(manifest, records, catalog, findings, events))
            emit("run.finish", status=manifest["status"])
        except Exception as exc:
            manifest.update(status="failed", error_type=type(exc).__name__)
            emit("run.error", error_type=type(exc).__name__)
            raise
        finally:
            manifest.update(finished=_utc(), event_count=len(events),
                            sha256={p.name: _sha(p) for p in directory.iterdir() if p.is_file()})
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
    cli.add_argument("--pages", type=_pages, help="1-based physical pages, e.g. 40,96 or 17-18")
    cli.add_argument("--ocr", choices=("auto", "always", "never"), default="auto")
    cli.add_argument("--max-features", type=int, default=10)
    cli.add_argument("--sample-size", type=int, default=16)
    cli.add_argument("--provider", choices=PROVIDERS, default="local")
    cli.add_argument("--model", dest="model_id")
    opts = vars(cli.parse_args())
    failed = False
    for pdf in opts.pop("pdf"):
        try:
            print(pdf.name, run(pdf, **opts), flush=True)
        except Exception as exc:
            # Never echo an arbitrary provider response, source text or credentials.
            failed = True
            message = str(exc) if isinstance(exc, ValueError) and str(exc).startswith("Set ") else ""
            print(pdf.name, type(exc).__name__, message, "See run directory under", opts["out"],
                  file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
