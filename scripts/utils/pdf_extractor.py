"""PDF download and text/image extraction with PyMuPDF."""

import logging

from PIL import Image

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3
except ImportError:  # older PyMuPDF only ships the legacy name
    import fitz

log = logging.getLogger("paklex.pdf")

PAGE_SEPARATOR = "\n--- PAGE {n} ---\n"


def _join_pages(page_texts):
    parts = []
    for n, text in enumerate(page_texts, start=1):
        parts.append(PAGE_SEPARATOR.format(n=n))
        parts.append(text)
    return "".join(parts).strip()


class PDFExtractor:
    def _extract(self, doc):
        try:
            return _join_pages(page.get_text() for page in doc)
        finally:
            doc.close()

    def extract_text_from_bytes(self, pdf_bytes):
        try:
            return self._extract(fitz.open(stream=pdf_bytes, filetype="pdf"))
        except Exception as exc:
            log.error("Could not read PDF from bytes: %s", exc)
            return ""

    def extract_text_from_path(self, pdf_path):
        try:
            return self._extract(fitz.open(pdf_path))
        except Exception as exc:
            log.error("Could not read PDF %s: %s", pdf_path, exc)
            return ""

    def extract_pages_from_bytes(self, pdf_bytes):
        """Return a list with the raw text of each page (used by statute parsers)."""
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            return [page.get_text() for page in doc]
        finally:
            doc.close()

    def is_scanned(self, text, threshold=150):
        return len(text.split()) < threshold

    def get_page_images(self, pdf_bytes, dpi=250):
        images = []
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            for page in doc:
                pix = page.get_pixmap(dpi=dpi)
                mode = "RGBA" if pix.alpha else "RGB"
                img = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
                images.append(img.convert("RGB"))
        finally:
            doc.close()
        return images

    def download_pdf(self, url, session, timeout=30):
        """Download a PDF. `session` is a PoliteSession or a requests.Session."""
        try:
            resp = session.get(url, timeout=timeout)
            if resp is None:
                log.error("PDF download failed: %s", url)
                return None
            resp.raise_for_status()
            data = resp.content
            if not data.lstrip()[:5].startswith(b"%PDF"):
                log.error("Response is not a PDF (%s, %d bytes): %s",
                          resp.headers.get("content-type"), len(data), url)
                return None
            return data
        except Exception as exc:
            log.error("PDF download error for %s: %s", url, exc)
            return None
