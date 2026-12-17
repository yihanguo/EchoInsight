"""Network-free PDF cases exercising real page layout, evidence IDs and resume."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from echoinsight.civitas.ingest import ingest


class IngestTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pdf = self.root / "report.pdf"
        self.events = []

    def emit(self, event, **fields):
        self.events.append((event, fields))

    def fixture(self, amount="(4.1)"):
        pdf = Canvas(str(self.pdf), pagesize=(500, 500), invariant=1)
        pdf.drawString(30, 458, "Revenue ($ in thousands)")
        pdf.drawString(30, 432, "Housing")
        pdf.drawString(210, 432, amount)
        pdf.drawString(320, 432, "1,212")
        pdf.drawString(30, 410, "Total homes sold 19,753 16,928 2,825")
        pdf.drawString(30, 374, '“This then all goes')
        pdf.drawString(30, 360, 'into a PDF.”')
        pdf.drawString(30, 346, '“Applications are seldom complete.”')
        pdf.drawString(30, 332, 'The authors add their own commentary.')
        pdf.showPage()
        pdf.grid([30, 160, 240], [380, 410, 440])
        pdf.drawString(35, 419, "Product")
        pdf.drawString(165, 419, "Quantity")
        pdf.drawString(35, 390, "Widget")
        pdf.drawString(165, 390, "10")
        pdf.showPage()
        pdf.showPage()
        pdf.save()

    def test_native_boundaries_and_numbers(self):
        self.fixture()
        run = ingest(self.pdf, self.root, self.emit)
        records = run["records"]
        self.assertEqual(run["page_count"], 3)
        self.assertEqual([p["status"] for p in run["pages"]], ["ok", "ok", "empty"])
        self.assertEqual(records[1]["cells"], ["Housing", "(4.1)", "1,212"])
        self.assertEqual(records[2]["cells"], ["Total homes sold", "19,753", "16,928", "2,825"])
        self.assertEqual([r["text"] for r in records if r["kind"] == "quote"],
                         ['“This then all goes into a PDF.”', '“Applications are seldom complete.”'])
        self.assertEqual([r["cells"] for r in records if r["page"] == 2],
                         [["Product", "Quantity"], ["Widget", "10"]])
        self.assertTrue(all(r["bbox"][1] < r["bbox"][3] for r in records))
        self.assertEqual(len(set(r["id"] for r in records)), len(records))
        self.assertNotIn("Housing", json.dumps(self.events))

    def test_restart_reuses_intact_pages_and_preserves_record_ids(self):
        self.fixture()
        def interrupt(event, **info):
            if info["page"] == 2:
                raise InterruptedError
        with self.assertRaises(InterruptedError):
            ingest(self.pdf, self.root, interrupt)
        run = ingest(self.pdf, self.root, self.emit)
        self.assertEqual([e["cache_hit"] for _, e in self.events], [True, True, False])
        next(self.root.rglob("2.page")).write_bytes(b"partial")
        selected = ingest(self.pdf, self.root, self.emit, pages=[2, 2])
        self.assertFalse(self.events[-1][1]["cache_hit"])
        self.assertEqual(selected["records"], [r for r in run["records"] if r["page"] == 2])
        self.fixture("0")
        changed = ingest(self.pdf, self.root, self.emit, pages=[1])
        self.assertNotEqual(changed["doc_id"], run["doc_id"])
        self.assertFalse(self.events[-1][1]["cache_hit"])

    def test_currency_signs_belong_to_following_value_and_dash_stays_distinct(self):
        pdf = Canvas(str(self.pdf), pagesize=(500, 500))
        pdf.drawString(30, 460, "Revenue $ 1,933,111 $ 1,716,607 $ (216,504) (12.6) %")
        pdf.drawString(30, 440, "More than four weeks 2% 8% - 0% 2%")
        pdf.save()
        records = ingest(self.pdf, self.root, self.emit)["records"]
        self.assertEqual(records[0]["cells"],
                         ["Revenue", "$1,933,111", "$1,716,607", "$(216,504)", "(12.6)%"])
        self.assertEqual(records[1]["cells"],
                         ["More than four weeks", "2%", "8%", "-", "0%", "2%"])

    def test_adjacent_columns_do_not_mix_quote_and_narrative(self):
        pdf = Canvas(str(self.pdf), pagesize=(500, 500))
        for i in range(6):
            pdf.drawString(20, 460-i*14, "The author reports on maintenance.")
            quote = ("“" if i == 0 else "") + "The resident spoke about repairs."
            pdf.drawString(280, 460-i*14, quote + ("”" if i == 5 else ""))
        pdf.save()
        records = ingest(self.pdf, self.root, self.emit)["records"]
        self.assertEqual([r["kind"] for r in records], ["text", "quote"])
        self.assertEqual(records[1]["text"].count("resident"), 6)
        self.assertNotIn("author", records[1]["text"])

    def test_invalid_inputs(self):
        self.pdf.write_bytes(b"<html>not a PDF</html>")
        with self.assertRaises(ValueError):
            ingest(self.pdf, self.root, self.emit)
        self.fixture()
        for pages in ([], [0], [-1], [4], [True]):
            with self.assertRaises(ValueError):
                ingest(self.pdf, self.root, self.emit, pages=pages)
        self.assertFalse(self.events)

    def scanned(self):
        img = Image.new("RGB", (900, 900), "white")
        draw = ImageDraw.Draw(img)
        draw.text((100, 310), "Housing revenue", font=ImageFont.load_default(size=65), fill="black")
        pdf = Canvas(str(self.pdf), pagesize=(500, 500))
        pdf.drawImage(ImageReader(img), 0, 50, 500, 450)
        pdf.drawString(15, 20, "Report footer")
        pdf.save()

    def test_footer_does_not_suppress_ocr(self):
        self.scanned()
        run = ingest(self.pdf, self.root, self.emit, ocr="never")
        self.assertEqual(run["pages"][0]["status"], "needs_ocr")
        with patch("echoinsight.civitas.ingest.subprocess.run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(RuntimeError, "Tesseract"):
                ingest(self.pdf, self.root, self.emit)
        self.assertEqual(self.events[-1][0], "ingest.error")

    @unittest.skipUnless(shutil.which("tesseract"), "Tesseract is optional")
    def test_ocr_page_coordinates(self):
        self.scanned()
        run = ingest(self.pdf, self.root, self.emit)
        record = next(r for r in run["records"] if "Housing" in r["text"])
        self.assertEqual(record["method"], "ocr")
        self.assertTrue(140 < record["bbox"][1] < 195)
