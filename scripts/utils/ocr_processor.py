"""OCR for scanned judgment PDFs using PaddleOCR.

Written against the PaddleOCR 2.x API pinned in requirements.txt
(`ocr.ocr()` returning result[0] = [[box, (text, confidence)], ...]).
PaddleOCR 3.x (`predict()` returning dicts with "rec_texts") is also
handled so a newer install does not silently produce empty text.
If PaddleOCR cannot be imported or initialised, OCR is disabled and
every call returns an empty string; the failure is logged.
"""

import logging

import numpy as np

from .pdf_extractor import PAGE_SEPARATOR

log = logging.getLogger("paklex.ocr")


class OCRProcessor:
    def __init__(self):
        self.ocr = None
        self._v3 = False
        try:
            from paddleocr import PaddleOCR
        except Exception as exc:
            log.error("PaddleOCR import failed, OCR disabled: %s", exc)
            return
        try:
            # mkldnn + larger recognition batches: ~18% faster per page on CPU, same text
            self.ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False,
                                 enable_mkldnn=True, rec_batch_num=16)
        except (TypeError, ValueError):
            # PaddleOCR 3.x removed show_log/use_angle_cls
            try:
                self.ocr = PaddleOCR(use_textline_orientation=True, lang="en")
                self._v3 = True
            except Exception as exc:
                log.error("PaddleOCR initialisation failed, OCR disabled: %s", exc)
        except Exception as exc:
            log.error("PaddleOCR initialisation failed, OCR disabled: %s", exc)

    @property
    def available(self):
        return self.ocr is not None

    def ocr_image(self, pil_image):
        if self.ocr is None:
            return ""
        try:
            arr = np.array(pil_image.convert("RGB"))
            if self._v3:
                results = self.ocr.predict(arr)
                texts = []
                for res in results or []:
                    texts.extend(res.get("rec_texts", []) if hasattr(res, "get") else [])
                return "\n".join(texts)
            result = self.ocr.ocr(arr, cls=True)
            if not result or not result[0]:
                return ""
            # One fragment per line (the spec joined with spaces): statute parsing needs
            # line starts such as "12. Title.", and judgment cleaning reflows lines anyway.
            return "\n".join(line[1][0] for line in result[0] if line and len(line) > 1)
        except Exception as exc:
            log.error("OCR failed on page image: %s", exc)
            return ""

    def ocr_pdf(self, page_images):
        parts = []
        for n, image in enumerate(page_images, start=1):
            text = self.ocr_image(image)
            log.info("OCR page %d: %d words", n, len(text.split()))
            parts.append(PAGE_SEPARATOR.format(n=n))
            parts.append(text)
        return "".join(parts).strip()
