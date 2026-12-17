"""Page-local PDF extraction. Preserve signs, labels and coordinates for discovery."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path
from statistics import median

import pdfplumber

# Increment when changing layout or OCR policy to invalidate old checkpoints.
_VERSION = "2"
_NUMBER = re.compile(r"^[(−+\-$€£]*\d[\d,.]*[%)]*$")
_QUOTE = re.compile(r'''^(?:[•‣▪-]\s*)?["“‘«]''')
_BULLET = re.compile(r"^[•‣▪]|^[-*]\s")
_MONEY = re.compile(r"([$£€]+)\s+(?=[(\d])")


def _bounds(words):
    return [round(op(w[key] for w in words), 2) for key, op in (
        ("x0", min), ("top", min), ("x1", max), ("bottom", max)
    )]


def _ocr_words(page):
    """Read a single page in memory. OCR pixels are mapped to PDF points."""
    dpi = min(300, int(72 * math.sqrt(20_000_000 / (page.width * page.height))))
    if dpi < 1:
        raise ValueError("Page too large for OCR")
    image = page.to_image(resolution=dpi, force_mediabox=True).original
    data = io.BytesIO()
    image.save(data, format="PNG")
    sx, sy = page.width / image.width, page.height / image.height
    image.close()
    try:
        run = subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", "eng", "tsv"],
            input=data.getvalue(), capture_output=True, timeout=90, check=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("This page requires OCR. Install Tesseract with English data.") from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"OCR failed on page {page.page_number}") from exc

    words = []
    for row in csv.DictReader(io.StringIO(run.stdout.decode()), delimiter="\t",
                              quoting=csv.QUOTE_NONE):
        if row["level"] != "5" or not row["text"].strip():
            continue
        x = page.bbox[0] + sx * int(row["left"])
        y = page.bbox[1] + sy * int(row["top"])
        words.append(dict(text=row["text"], x0=x, top=y,
                          x1=x + sx * int(row["width"]), bottom=y + sy * int(row["height"])))
    return words


def _lines(words):
    """Group baseline neighbors, even where numbers are far from row labels."""
    line = []
    for word in sorted(words, key=lambda w: w["bottom"]):
        height = max(1, word["bottom"] - word["top"])
        if line and word["bottom"] - line[0]["bottom"] > 0.55 * height:
            yield sorted(line, key=lambda w: w["x0"])
            line = []
        line.append(word)
    if line:
        yield sorted(line, key=lambda w: w["x0"])


def _cells(line, text, size):
    """Recover unruled rows. Leave ambiguous monetary prose untouched."""
    if "|" in text:
        return [s.strip() for s in text.strip("|").split("|")]
    # A currency sign can be closer to the previous value than its own.
    # Resolve complete numeric suffixes before using horizontal gap sizes.
    suffix = re.sub(r"(?<=[\d)])\s+%", "%", _MONEY.sub(r"\1", text))
    tokens = suffix.split()
    i = len(tokens)
    while i and (_NUMBER.match(tokens[i - 1]) or tokens[i - 1] in ("-", "–", "—")):
        i -= 1
    if len(tokens) - i >= 2 and any(_NUMBER.match(v) for v in tokens[i:]):
        return ([" ".join(tokens[:i])] if i else []) + tokens[i:]
    gaps = [b["x0"] - a["x1"] for a, b in zip(line, line[1:])]
    groups = [line[0]["text"]]
    for gap, w in zip(gaps, line[1:]):
        if gap > size:
            groups.append(w["text"])
        else:
            groups[-1] += " " + w["text"]
    groups = [_MONEY.sub(r"\1", g) for g in groups]
    if len(groups) > 1 and any(_NUMBER.match(g) for g in groups):
        return groups
    return []


def _columns(words, page):
    """Split two-column prose only when a sustained gutter separates both sides."""
    mid = (page.bbox[0] + page.bbox[2]) / 2
    gap = page.width * .02
    # A centered quote can extend into the gutter. Require repeated evidence
    # of prose on both sides before tolerating any overlap there.
    separated = sum(
        any(a["x1"] < mid - gap and b["x0"] > mid + gap
            for a, b in zip(line, line[1:]))
        for line in _lines(words)
    )
    crossing = sum(w["x0"] <= mid <= w["x1"] for w in words)
    if separated < 4 or separated < crossing * 2:
        return [words]
    left, right = [], []
    for line in _lines(words):
        # Keep contiguous words together so short words near the gutter do
        # not migrate to the preceding column.
        start = 0
        for i, word in enumerate(line):
            if i + 1 == len(line) or line[i + 1]["x0"] - word["x1"] > gap:
                side = left if (line[start]["x0"] + word["x1"]) / 2 < mid else right
                side.extend(line[start:i + 1])
                start = i + 1
    if all(sum(w["text"].isalpha() for w in col) >= 20 for col in (left, right)):
        return [left, right]
    return [words]


def _blocks(page, words, native):
    """Combine ruled tables, unruled rows and prose in physical reading order."""
    items = []
    if native and len(page.edges) >= 4:
        for table in page.find_tables():
            if len(table.rows) < 2 or len(table.columns) < 2:
                continue
            for row, raw in zip(table.rows, table.extract()):
                cells = [" ".join((value or "").split()) for value in raw]
                if any(cells):
                    items.append(dict(kind="table_row", text=" | ".join(cells), cells=cells,
                                      bbox=[round(v, 2) for v in row.bbox]))
            left, top, right, bottom = table.bbox
            words = [w for w in words if not (
                left <= (w["x0"] + w["x1"]) / 2 <= right
                and top <= (w["top"] + w["bottom"]) / 2 <= bottom
            )]
    columns = [words] if items else _columns(words, page)
    if len(columns) == 2:
        return [item for column in columns for item in _blocks(page, column, False)]
    for line in _lines(words):
        box = _bounds(line)
        text = " ".join(w["text"] for w in line).strip()
        if not text:
            continue
        if text.isdigit() and (box[3] < 0.07 * page.height or box[1] > 0.93 * page.height):
            continue
        size = median(w["bottom"] - w["top"] for w in line)
        cells = _cells(line, text, size)
        if cells:
            items.append(dict(kind="table_row", text=text, cells=cells, bbox=box))
        else:
            inline = re.match(r"^‘[^’]+’[,;]?\s", text)
            kind = "quote" if _QUOTE.match(text) and not inline else "text"
            items.append(dict(kind=kind, text=text, bbox=box))

    # Never merge a row, an opening quotation or a bullet into another record.
    blocks = []
    for item in sorted(items, key=lambda b: (b["bbox"][1], b["bbox"][0])):
        prev = blocks[-1] if blocks else None
        if (prev and prev["kind"] != "table_row" and item["kind"] == "text"
                and not _BULLET.match(item["text"])):
            a, b = prev["bbox"], item["bbox"]
            height = b[3] - b[1]
            closed = prev["kind"] == "quote" and prev["text"].endswith(('"', '”', '’', '»'))
            indent = 8 if prev["kind"] == "quote" else 2
            if (not closed and -0.3 * height <= b[1] - a[3] <= 0.65 * height
                    and abs(b[0] - a[0]) <= indent * height and len(prev["text"]) < 1400):
                prev["text"] += " " + item["text"]
                prev["bbox"] = [min(a[0], b[0]), a[1], max(a[2], b[2]), b[3]]
                continue
        blocks.append(item)
    return blocks


def _parse(page, doc_id, ocr):
    native = page.dedupe_chars() if ocr != "always" else None
    words = native.extract_words(x_tolerance=2) if native else []
    # Some facing-page exports include the adjacent page outside the media box.
    words = [w for w in words if page.bbox[0] <= (w["x0"] + w["x1"]) / 2 <= page.bbox[2]]
    body = [w for w in words if .1 * page.height < w["top"] < .9 * page.height]
    image_body = any(img["width"] * img["height"] > .25 * page.width * page.height
                     for img in page.images)
    needs_ocr = not words or (image_body and len(body) < 4)
    use_ocr = ocr == "always" or (ocr == "auto" and needs_ocr and bool(page.images or page.curves))
    if use_ocr:
        words = _ocr_words(page)
    method = "ocr" if use_ocr else "native"
    blocks = _blocks(page if use_ocr else native, words, not use_ocr)
    for i, block in enumerate(blocks, 1):
        record_id = f"{doc_id}.p{page.page_number}.r{i}"
        block["revision"] = hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()
        block.update(id=record_id, doc_id=doc_id, page=page.page_number, method=method)
    status = "ok" if blocks else "empty"
    if ocr == "never" and image_body and needs_ocr:
        status = "needs_ocr"
    info = dict(doc_id=doc_id, page=page.page_number, status=status, method=method,
                record_count=len(blocks), width=round(page.width, 2),
                height=round(page.height, 2), rotation=page.rotation)
    return info, blocks


def _checkpoint(file, page, doc_id, mode):
    """Treat partial writes or corrupted cached pages as cache misses."""
    if file.exists():
        try:
            digest, raw = file.read_bytes().split(b"\n", 1)
            if hashlib.sha256(raw).hexdigest().encode() == digest:
                info, records = json.loads(raw)
                if info["doc_id"] == doc_id and info["page"] == page.page_number:
                    return info, records, True
        except (ValueError, TypeError, KeyError):
            pass
    info, records = _parse(page, doc_id, mode)
    raw = json.dumps([info, records], ensure_ascii=False, allow_nan=False).encode()
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as tmp:
        tmp.write(hashlib.sha256(raw).hexdigest().encode() + b"\n" + raw)
    Path(tmp.name).replace(file)
    return info, records, False


def ingest(path: Path, out_dir: Path, emit, *, pages: list[int] | None = None,
           ocr: str = "auto") -> dict:
    """Extract selected physical pages, keeping page caches private to the output root."""
    mode = {"force": "always", "off": "never"}.get(ocr, ocr)
    if mode not in ("auto", "never", "always"):
        raise ValueError("ocr must be auto, never or always")
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        head = source.read(1024)
        if b"%PDF-" not in head:
            raise ValueError("Missing PDF header")
        digest.update(head)
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
        sha = digest.hexdigest()
        doc_id = "doc-" + sha[:20]
        source.seek(0)
        with pdfplumber.open(source) as pdf:
            count = len(pdf.pages)
            selection = list(range(1, count + 1)) if pages is None else list(pages)
            if not selection or any(type(n) is not int or not 1 <= n <= count for n in selection):
                raise ValueError(f"Select physical pages from 1 through {count}")
            cache = Path(out_dir) / ".pages" / sha / f"{_VERSION}-{pdfplumber.__version__}-{mode}"
            cache.mkdir(parents=True, exist_ok=True)
            records, summaries = [], []
            for n in sorted(set(selection)):
                page = pdf.pages[n - 1]
                try:
                    info, batch, hit = _checkpoint(cache / f"{n}.page", page, doc_id, mode)
                except Exception as exc:
                    emit("ingest.error", page=n, doc_id=doc_id, error_type=type(exc).__name__)
                    raise
                finally:
                    page.close()
                summaries.append(info)
                records.extend(batch)
                emit("ingest.page", **info, cache_hit=hit)
    return dict(doc_id=doc_id, sha256=sha, page_count=count, records=records, pages=summaries)
