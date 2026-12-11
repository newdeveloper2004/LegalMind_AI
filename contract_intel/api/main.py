from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import tempfile
import textwrap
import uuid
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Generator

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CLAUSES_DIR = DATA_DIR / "clauses"
REPORTS_DIR = ROOT / "reports"
WEB_DIR = ROOT / "web"
UPLOAD_DIR = ROOT / "contracts" / "raw"
DB_PATH = Path(
    os.environ.get("CONTRACT_INTEL_DB_PATH", str(DATA_DIR / "contracts.sqlite3"))
).expanduser().resolve()
STATUTES_PATH = Path(
    os.environ.get(
        "CONTRACT_INTEL_STATUTES",
        str(ROOT.parent / "output" / "statutes" / "all_statutes.csv"),
    )
).expanduser().resolve()
DEFAULT_MODEL_DIR = ROOT / "models" / "legalbert_clause_final"
MODEL_DIR = Path(
    os.environ.get("CONTRACT_INTEL_CLAUSE_MODEL", str(DEFAULT_MODEL_DIR))
).expanduser().resolve()
DEFAULT_RISK_MODEL_DIR = ROOT / "models" / "legalbert_risk"
RISK_MODEL_DIR = Path(
    os.environ.get("CONTRACT_INTEL_RISK_MODEL", str(DEFAULT_RISK_MODEL_DIR))
).expanduser().resolve()
XGB_RISK_MODEL_DIR = ROOT / "models" / "xgb_risk_score"
SENTENCE_MODEL_DIR = ROOT / "models" / "sentence_bert"
NLI_MODEL_DIR = ROOT / "models" / "nli_contradiction"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_DOCX_UNCOMPRESSED_BYTES = 250 * 1024 * 1024
MAX_LLM_RESULT_BYTES = 5 * 1024 * 1024
READ_SIZE = 1024 * 1024
RELEVANT_ACTS = [
    "Contract Act 1872",
    "Sale of Goods Act 1930",
    "Transfer of Property Act 1882",
    "Partnership Act 1932",
    "Specific Relief Act 1877",
    "Arbitration Act 1940",
    "Limitation Act 1908",
    "Industrial and Commercial Employment (Standing Orders) Ordinance 1968",
    "Payment of Wages Act 1936",
    "Bonded Labour System (Abolition) Act 1992",
]

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("legalmind.contract_intel.api")

app = FastAPI(
    title="LegalMind Contract Intelligence API",
    version="1.0.0",
    description=(
        "Local contract analysis API. Results are informational and are not legal advice."
    ),
)
app.mount("/ui", StaticFiles(directory=WEB_DIR), name="contract-ui")


@app.get("/", include_in_schema=False)
def contract_dashboard() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _connection() -> Generator[sqlite3.Connection, None, None]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def _initialize_database() -> None:
    with _connection() as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS contract_jobs (
                id TEXT PRIMARY KEY,
                original_filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                status TEXT NOT NULL CHECK (
                    status IN ('queued', 'processing', 'completed', 'failed')
                ),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                error TEXT,
                report_json TEXT
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS ix_contract_jobs_created_at "
            "ON contract_jobs(created_at)"
        )


def _update_job(
    job_id: str,
    *,
    job_status: str,
    error: str | None = None,
    report_json: str | None = None,
) -> None:
    with _connection() as connection:
        result = connection.execute(
            """
            UPDATE contract_jobs
            SET status = ?, updated_at = ?, error = ?, report_json = ?
            WHERE id = ?
            """,
            (job_status, _utc_now(), error, report_json, job_id),
        )
        if result.rowcount != 1:
            raise KeyError(f"Unknown contract job: {job_id}")


def _load_python_file(module_name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _libreoffice_executable() -> str | None:
    configured = os.environ.get("CONTRACT_INTEL_LIBREOFFICE")
    if configured:
        executable = Path(configured).expanduser()
        return str(executable) if executable.is_file() else None
    return shutil.which("soffice") or shutil.which("libreoffice")


def _validate_docx(path: Path) -> None:
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                raise ValueError("The uploaded DOCX is missing required document parts.")
            if sum(item.file_size for item in archive.infolist()) > MAX_DOCX_UNCOMPRESSED_BYTES:
                raise ValueError("The DOCX expands beyond the 250 MB processing limit.")
    except zipfile.BadZipFile as exc:
        raise ValueError("The uploaded file is not a valid DOCX document.") from exc


def _validate_text(path: Path) -> None:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("The uploaded text file must be valid UTF-8.") from exc
    if "\x00" in text:
        raise ValueError("The uploaded text file contains binary data.")
    if not text.strip():
        raise ValueError("The uploaded text file is empty.")


def _convert_text_to_pdf(text_path: Path) -> Path:
    _validate_text(text_path)
    text = text_path.read_text(encoding="utf-8-sig")
    lines: list[str] = []
    for source_line in text.splitlines():
        if not source_line.strip():
            lines.append("")
            continue
        lines.extend(
            textwrap.wrap(
                source_line,
                width=92,
                break_long_words=True,
                break_on_hyphens=False,
            )
        )

    import pymupdf

    pdf_path = text_path.with_suffix(".pdf")
    font_candidates = [
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arial.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    font_path = (
        next((candidate for candidate in font_candidates if candidate.is_file()), None)
        if not text.isascii()
        else None
    )
    font_name = "contract_text" if font_path else "helv"

    document = pymupdf.open()
    try:
        page = None
        y = 54
        for line in lines:
            if page is None or y > 738:
                page = document.new_page(width=612, height=792)
                y = 54
            if line:
                page.insert_text(
                    (54, y),
                    line,
                    fontname=font_name,
                    fontfile=str(font_path) if font_path else None,
                    fontsize=10,
                )
            y += 14
        document.save(pdf_path)
    finally:
        document.close()
    return pdf_path


def _convert_docx_to_pdf(docx_path: Path) -> Path:
    executable = _libreoffice_executable()
    if executable is None:
        raise RuntimeError(
            "DOCX conversion requires LibreOffice. Install it or set "
            "CONTRACT_INTEL_LIBREOFFICE to the soffice executable."
        )

    converted_path = docx_path.with_suffix(".pdf")
    with tempfile.TemporaryDirectory(prefix="legalmind-docx-") as output_dir:
        result = subprocess.run(
            [
                executable,
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                output_dir,
                str(docx_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        temporary_pdf = Path(output_dir) / converted_path.name
        if result.returncode != 0 or not temporary_pdf.is_file():
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(
                f"LibreOffice could not convert the DOCX to PDF: {detail[:500]}"
            )
        shutil.copy2(temporary_pdf, converted_path)
    return converted_path


def _decode_llm_results(
    content: bytes, expected_clause_ids: set[str]
) -> list[dict[str, str]]:
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("LLM results must be UTF-8 JSONL.") from exc

    results: list[dict[str, str]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}.") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Line {line_number} must contain a JSON object.")
        clause_id = row.get("clause_id")
        raw = row.get("raw")
        if not isinstance(clause_id, str) or not isinstance(raw, str):
            raise ValueError(
                f"Line {line_number} must contain string clause_id and raw fields."
            )
        if clause_id not in expected_clause_ids:
            raise ValueError(f"Unexpected clause_id on line {line_number}.")
        if clause_id in seen:
            raise ValueError(f"Duplicate clause_id on line {line_number}.")
        seen.add(clause_id)
        results.append({"clause_id": clause_id, "raw": raw})

    if not results:
        raise ValueError("The LLM results file contains no result rows.")
    return results


@lru_cache(maxsize=1)
def _load_analysis_engine() -> tuple[Any, Any, Any, Any, Any]:
    if not STATUTES_PATH.is_file():
        raise FileNotFoundError(
            "PakLex statutes CSV not found. Set CONTRACT_INTEL_STATUTES to a valid CSV."
        )

    ingest_module = _load_python_file(
        "_legalmind_contract_ingest", ROOT / "ingest" / "run_ingest.py"
    )
    pipeline = _load_python_file(
        "_legalmind_contract_pipeline", ROOT / "pipeline" / "run.py"
    )
    model_dir = str(MODEL_DIR) if (MODEL_DIR / "config.json").is_file() else None
    risk_model_dir = (
        str(RISK_MODEL_DIR) if (RISK_MODEL_DIR / "config.json").is_file() else None
    )
    index = pipeline.build_index(str(STATUTES_PATH), act_filter=RELEVANT_ACTS)
    typer = pipeline.ClauseTyper(model_dir)
    risk_typer = pipeline.RiskClassifier(risk_model_dir)
    if model_dir is None:
        logger.warning(
            "LegalBERT clause model is not installed at %s; using heading-based types.",
            MODEL_DIR,
        )
    if risk_model_dir is None:
        logger.warning(
            "LegalBERT risk model is not available at %s; risk predictions use available signals only.",
            RISK_MODEL_DIR,
        )
    return ingest_module, pipeline, index, typer, risk_typer


def _analyse_upload(job_id: str, source_path: Path) -> None:
    _update_job(job_id, job_status="processing")
    try:
        ingest_module, pipeline, index, typer, risk_typer = _load_analysis_engine()
        if source_path.suffix.lower() == ".docx":
            analysis_pdf = _convert_docx_to_pdf(source_path)
        elif source_path.suffix.lower() == ".txt":
            analysis_pdf = _convert_text_to_pdf(source_path)
        else:
            analysis_pdf = source_path
        record = ingest_module.ingest(str(analysis_pdf), str(CLAUSES_DIR))
        if record is None:
            raise ValueError(
                "This PDF appears to be scanned or has no selectable text. "
                "OCR is not supported; upload a text-based PDF."
            )

        model_dir = str(MODEL_DIR) if (MODEL_DIR / "config.json").is_file() else None
        pipeline.stage1(
            job_id,
            model_dir=model_dir,
            statutes=str(STATUTES_PATH),
            llm_mode="selective",
            ix=index,
            typer=typer,
            risk_typer=risk_typer,
        )
        pipeline.merge(job_id)

        report_path = REPORTS_DIR / f"{job_id}.report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        _update_job(
            job_id,
            job_status="completed",
            report_json=json.dumps(report, ensure_ascii=False),
        )
    except Exception as exc:
        logger.exception("Contract analysis failed for job %s", job_id)
        _update_job(
            job_id,
            job_status="failed",
            error=f"{type(exc).__name__}: {exc}",
        )


def _job_payload(row: sqlite3.Row) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": row["id"],
        "filename": row["original_filename"],
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
    if row["error"]:
        payload["error"] = row["error"]
    if row["report_json"]:
        payload["report"] = json.loads(row["report_json"])
    return payload


_initialize_database()


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "paklex_statutes_available": STATUTES_PATH.is_file(),
        "clause_model_available": (MODEL_DIR / "config.json").is_file(),
        "risk_model_available": (RISK_MODEL_DIR / "config.json").is_file(),
        "xgb_risk_score_available": all(
            (XGB_RISK_MODEL_DIR / filename).is_file()
            for filename in ("model.json", "vectorizer.joblib")
        ),
        "clause_relations_available": all(
            (model_dir / "config.json").is_file()
            for model_dir in (SENTENCE_MODEL_DIR, NLI_MODEL_DIR)
        ),
        "database": "sqlite",
    }


@app.post("/contracts", status_code=status.HTTP_202_ACCEPTED)
async def upload_contract(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> dict[str, str]:
    original_filename = Path((file.filename or "contract.pdf").replace("\\", "/")).name
    extension = Path(original_filename).suffix.lower()
    if extension not in {".pdf", ".docx", ".txt"}:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF, DOCX, and UTF-8 TXT uploads are supported.",
        )
    if extension == ".docx" and _libreoffice_executable() is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "DOCX conversion is unavailable. Install LibreOffice or set "
                "CONTRACT_INTEL_LIBREOFFICE to the soffice executable."
            ),
        )

    header = await file.read(5)
    is_valid_header = (
        header.startswith(b"%PDF-")
        if extension == ".pdf"
        else header.startswith(b"PK")
        if extension == ".docx"
        else True
    )
    if not is_valid_header:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"The uploaded file is not a valid {extension[1:].upper()} document.",
        )
    await file.seek(0)

    job_id = uuid.uuid4().hex
    temporary_path = UPLOAD_DIR / f"{job_id}.uploading"
    stored_path = UPLOAD_DIR / f"{job_id}{extension}"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0

    try:
        with temporary_path.open("xb") as output:
            while True:
                chunk = await file.read(READ_SIZE)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail="Uploads are limited to 50 MB.",
                    )
                digest.update(chunk)
                output.write(chunk)
        if extension == ".docx":
            _validate_docx(temporary_path)
        elif extension == ".txt":
            _validate_text(temporary_path)
        os.replace(temporary_path, stored_path)
    except ValueError as exc:
        temporary_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc
    except HTTPException:
        temporary_path.unlink(missing_ok=True)
        raise
    except OSError as exc:
        temporary_path.unlink(missing_ok=True)
        logger.exception("Unable to store uploaded contract")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The uploaded PDF could not be stored.",
        ) from exc

    now = _utc_now()
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO contract_jobs (
                id, original_filename, stored_path, content_sha256,
                status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 'queued', ?, ?)
            """,
            (
                job_id,
                original_filename,
                str(stored_path),
                digest.hexdigest(),
                now,
                now,
            ),
        )

    background_tasks.add_task(_analyse_upload, job_id, stored_path)
    return {"id": job_id, "status": "queued", "poll_url": f"/contracts/{job_id}"}


@app.get("/contracts")
def list_contracts() -> dict[str, list[dict[str, str | None]]]:
    with _connection() as connection:
        rows = connection.execute(
            """
            SELECT id, original_filename, status, created_at, updated_at, error
            FROM contract_jobs
            ORDER BY created_at DESC, id DESC
            LIMIT 20
            """
        ).fetchall()
    return {
        "contracts": [
            {
                "id": row["id"],
                "filename": row["original_filename"],
                "status": row["status"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "error": row["error"],
            }
            for row in rows
        ]
    }


@app.post("/contracts/{job_id}/llm-results")
async def import_llm_results(job_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    if Path(file.filename or "").suffix.lower() != ".jsonl":
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="LLM assessor results must be uploaded as a .jsonl file.",
        )
    content = await file.read(MAX_LLM_RESULT_BYTES + 1)
    if len(content) > MAX_LLM_RESULT_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="LLM result uploads are limited to 5 MB.",
        )

    with _connection() as connection:
        job = connection.execute(
            "SELECT status FROM contract_jobs WHERE id = ?", (job_id,)
        ).fetchone()
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Contract analysis job not found.",
        )
    if job["status"] != "completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="LLM results can only be imported after the rules analysis completes.",
        )

    stage1_path = REPORTS_DIR / f"{job_id}.stage1.json"
    if not stage1_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The staged clause data for this job is unavailable.",
        )
    stage1 = json.loads(stage1_path.read_text(encoding="utf-8"))
    expected_clause_ids = {
        clause["clause_id"]
        for clause in stage1["clauses"]
        if clause.get("send_to_llm")
    }
    if not expected_clause_ids:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No clauses were queued for LLM assessment.",
        )
    try:
        results = _decode_llm_results(content, expected_clause_ids)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    output_path = REPORTS_DIR / f"{job_id}.llm_out.jsonl"
    temporary_path = REPORTS_DIR / f"{job_id}.llm_out.uploading"
    try:
        with temporary_path.open("w", encoding="utf-8") as output:
            for result in results:
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
        os.replace(temporary_path, output_path)
        _, pipeline, _, _, _ = _load_analysis_engine()
        pipeline.merge(job_id)
        report_path = REPORTS_DIR / f"{job_id}.report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        _update_job(
            job_id,
            job_status="completed",
            report_json=json.dumps(report, ensure_ascii=False),
        )
    except Exception as exc:
        temporary_path.unlink(missing_ok=True)
        logger.exception("Unable to merge LLM results for job %s", job_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The LLM results could not be merged into the contract report.",
        ) from exc
    return {
        "id": job_id,
        "status": "completed",
        "llm_results_imported": len(results),
        "report": report,
    }


@app.get("/contracts/{job_id}")
def get_contract(job_id: str) -> dict[str, Any]:
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM contract_jobs WHERE id = ?", (job_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Contract analysis job not found.",
        )
    return _job_payload(row)


@app.get("/contracts/{job_id}/document")
def get_contract_document(job_id: str) -> FileResponse:
    with _connection() as connection:
        row = connection.execute(
            "SELECT status, stored_path FROM contract_jobs WHERE id = ?", (job_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Contract analysis job not found.",
        )
    if row["status"] not in {"completed", "failed"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The contract document is not ready yet.",
        )
    source_path = Path(row["stored_path"])
    pdf_path = (
        source_path.with_suffix(".pdf")
        if source_path.suffix.lower() in {".docx", ".txt"}
        else source_path
    )
    if not pdf_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The PDF used for analysis is unavailable.",
        )
    return FileResponse(pdf_path, media_type="application/pdf")
