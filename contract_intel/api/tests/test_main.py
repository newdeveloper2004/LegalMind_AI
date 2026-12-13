import re
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import api.main as api_module
from api.main import (
    _convert_text_to_pdf,
    _decode_llm_results,
    _validate_docx,
    _validate_text,
    contract_dashboard,
    health,
)


class HealthTests(unittest.TestCase):
    def test_reports_optional_model_availability(self):
        response = health()

        self.assertIn("xgb_risk_score_available", response)
        self.assertIn("clause_relations_available", response)
        self.assertIsInstance(response["xgb_risk_score_available"], bool)
        self.assertIsInstance(response["clause_relations_available"], bool)


class DashboardApiTests(unittest.TestCase):
    def test_dashboard_is_served_from_the_web_directory(self):
        response = contract_dashboard()

        self.assertEqual(Path(response.path), api_module.WEB_DIR / "index.html")
        self.assertTrue(Path(response.path).is_file())

    def test_recent_contract_list_omits_large_report_payloads(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "contracts.sqlite3"
            with patch.object(api_module, "DB_PATH", database_path):
                api_module._initialize_database()
                with api_module._connection() as connection:
                    connection.executemany(
                        """
                        INSERT INTO contract_jobs (
                            id, original_filename, stored_path, content_sha256,
                            status, created_at, updated_at, report_json
                        ) VALUES (?, ?, ?, ?, 'completed', ?, ?, ?)
                        """,
                        [
                            (
                                "older",
                                "older.pdf",
                                "older.pdf",
                                "hash-older",
                                "2025-01-01T10:00:00+00:00",
                                "2025-01-01T10:00:00+00:00",
                                '{"large":"report"}',
                            ),
                            (
                                "newer",
                                "newer.pdf",
                                "newer.pdf",
                                "hash-newer",
                                "2025-01-02T10:00:00+00:00",
                                "2025-01-02T10:00:00+00:00",
                                '{"large":"report"}',
                            ),
                        ],
                    )

                response = api_module.list_contracts()

        self.assertEqual(
            [item["id"] for item in response["contracts"]], ["newer", "older"]
        )
        self.assertNotIn("report", response["contracts"][0])


class LLMResultImportTests(unittest.TestCase):
    def test_accepts_expected_results(self):
        content = b'{"clause_id":"c001","raw":"{\\"risk\\":\\"Safe\\"}"}\n'

        results = _decode_llm_results(content, {"c001", "c002"})

        self.assertEqual(results, [{"clause_id": "c001", "raw": '{"risk":"Safe"}'}])

    def test_rejects_unexpected_clause(self):
        content = b'{"clause_id":"c999","raw":"{}"}\n'

        with self.assertRaisesRegex(ValueError, "Unexpected clause_id"):
            _decode_llm_results(content, {"c001"})

    def test_rejects_duplicate_clause(self):
        content = (
            b'{"clause_id":"c001","raw":"{}"}\n'
            b'{"clause_id":"c001","raw":"{}"}\n'
        )

        with self.assertRaisesRegex(ValueError, "Duplicate clause_id"):
            _decode_llm_results(content, {"c001"})

    def test_rejects_invalid_json_line(self):
        with self.assertRaisesRegex(ValueError, "Invalid JSON on line 1"):
            _decode_llm_results(b"{not-json}\n", {"c001"})


class DocxValidationTests(unittest.TestCase):
    def test_accepts_docx_with_required_parts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contract.docx"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("[Content_Types].xml", "<Types/>")
                archive.writestr("word/document.xml", "<document/>")

            _validate_docx(path)

    def test_rejects_zip_without_word_document(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.docx"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("[Content_Types].xml", "<Types/>")

            with self.assertRaisesRegex(ValueError, "missing required"):
                _validate_docx(path)

    def test_rejects_non_zip_docx(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.docx"
            path.write_bytes(b"not-a-docx")

            with self.assertRaisesRegex(ValueError, "valid DOCX"):
                _validate_docx(path)


class TextUploadTests(unittest.TestCase):
    def test_accepts_utf8_and_rejects_empty_or_binary_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contract.txt"
            path.write_text("Agreement text", encoding="utf-8")
            _validate_text(path)

            path.write_text(" \n\t", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "empty"):
                _validate_text(path)

            path.write_bytes(b"Agreement\x00text")
            with self.assertRaisesRegex(ValueError, "binary data"):
                _validate_text(path)

    def test_rejects_non_utf8_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contract.txt"
            path.write_bytes(b"\xff\xfe\x00")

            with self.assertRaisesRegex(ValueError, "valid UTF-8"):
                _validate_text(path)

    def test_converts_text_to_searchable_pdf(self):
        import pymupdf

        with tempfile.TemporaryDirectory() as directory:
            text_path = Path(directory) / "contract.txt"
            text_path.write_text("1. TERM: This agreement lasts for one year.", encoding="utf-8")

            pdf_path = _convert_text_to_pdf(text_path)

            self.assertEqual(pdf_path, text_path.with_suffix(".pdf"))
            with pymupdf.open(pdf_path) as document:
                self.assertEqual(len(document), 1)
                extracted_text = re.sub(r"\s+", " ", document[0].get_text())
                self.assertIn("This agreement lasts for one year", extracted_text)
                self.assertNotIn("\u00ad", extracted_text)


if __name__ == "__main__":
    unittest.main()
