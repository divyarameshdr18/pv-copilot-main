"""FastAPI API routes, request schemas, and document readers.

Separates route definitions and HTTP handling from application initialization.
"""
from __future__ import annotations

import io
import zipfile
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import config
from src import extraction, report as report_mod, storage
from src.logging_config import get_logger
from src.pipeline import run_analysis_multi
from src.settings_store import load_settings, save_settings

log = get_logger("upload")
logger_analysis = get_logger("analysis")
logger_report = get_logger("report")

router = APIRouter()


# --------------------------------------------------------------------------- #
# Request Schemas
# --------------------------------------------------------------------------- #
class AnalyzeRequest(BaseModel):
    narrative: str = Field(..., min_length=1)
    case_id: str = "PV-2026-00001"
    report_date: str = ""


class SettingsRequest(BaseModel):
    vector_backend: str | None = None
    embedding_model: str | None = None
    rag_engine: str | None = None
    top_k: int | None = None


class GroqKeyRequest(BaseModel):
    api_key: str = Field(..., min_length=1)


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/status")
def status() -> dict[str, Any]:
    from src import vector_store
    return {
        "llm_available": config.llm_available(),
        "llm_model": config.GROQ_MODEL,
        "embedding_models": config.EMBEDDING_MODELS,
        "settings": load_settings(),
        "vector_backends": {
            "active": "faiss",
            "faiss_models": vector_store.available_models(),
            "milvus_installed": False,
            "milvus_models": [],
        },
        "case_count": storage.count_cases(),
    }


@router.get("/settings")
def get_settings() -> dict[str, Any]:
    return load_settings()


@router.post("/settings")
def update_settings(req: SettingsRequest) -> dict[str, Any]:
    return save_settings(req.model_dump(exclude_none=True))


@router.post("/settings/groq-key")
def set_groq_key(req: GroqKeyRequest) -> dict[str, Any]:
    """Set the Groq API key at runtime (persisted to .env). Verifies it works."""
    config.set_groq_key(req.api_key)
    from src import llm
    llm._client_for.cache_clear()  # drop any cached client for the old key
    ok, detail = True, "Key set."
    try:
        llm.chat("test", "Reply with: OK", max_tokens=5)
    except Exception as exc:
        ok, detail = False, f"Key saved but a test call failed: {exc}"
    return {"llm_available": config.llm_available(), "verified": ok, "detail": detail}


@router.post("/extract")
def extract(req: AnalyzeRequest) -> dict[str, Any]:
    logger_analysis.info("Extract request received.")
    return extraction.extract_entities(req.narrative)


@router.post("/analyze")
def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    logger_analysis.info("Manual text analysis request received.")
    settings = load_settings()
    # Runs the concurrent multi-patient analysis flow
    return run_analysis_multi(
        req.narrative,
        case_id_base=req.case_id,
        report_date=req.report_date,
        source="manual",
        source_documents=["API request"],
        settings=settings,
    )


@router.post("/analyze/upload")
async def analyze_upload(
    file: UploadFile = File(...),
    case_id: str = "PV-2026-00001",
    report_date: str = "",
) -> dict[str, Any]:
    log.info("File upload analysis request received: %s", file.filename)
    data = await file.read()
    text = _read_document(data, file.filename or "upload")
    if not text.strip():
        log.error("Could not extract text from the uploaded file: %s", file.filename)
        raise HTTPException(422, "Could not extract text from the uploaded file.")
    
    stored_path = storage.save_upload(data, file.filename or "upload")
    settings = load_settings()
    
    return run_analysis_multi(
        text,
        case_id_base=case_id,
        report_date=report_date,
        source="upload",
        file_path=stored_path,
        file_name=file.filename,
        source_documents=[file.filename or "uploaded document"],
        settings=settings,
    )


@router.get("/history")
def history(limit: int = 100) -> list[dict[str, Any]]:
    return storage.list_cases(limit=limit)


@router.get("/cases/{row_id}")
def get_case(row_id: str) -> dict[str, Any]:
    record = storage.get_case(row_id)
    if not record:
        raise HTTPException(404, "Case not found.")
    return record


@router.get("/cases/{row_id}/report.{fmt}")
def download_report(row_id: str, fmt: str) -> StreamingResponse:
    logger_report.info("Report download request for case %s in format: %s", row_id[:8], fmt)
    record = storage.get_case(row_id)
    if not record:
        raise HTTPException(404, "Case not found.")
    report = record.get("report")
    if not report:
        raise HTTPException(400, "Report not available for this case (extraction failed).")
    exporters = {
        "pdf": (report_mod.to_pdf, "application/pdf"),
        "xlsx": (report_mod.to_excel,
                 "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        "json": (report_mod.to_json, "application/json"),
    }
    if fmt not in exporters:
        raise HTTPException(400, "Format must be pdf, xlsx, or json.")
    func, mime = exporters[fmt]
    payload = func(report)
    return StreamingResponse(
        io.BytesIO(payload), media_type=mime,
        headers={"Content-Disposition":
                 f'attachment; filename="{record.get("case_id") or row_id}.{fmt}"'},
    )


@router.post("/reports/download-all")
def download_all_reports(row_ids: list[str]) -> StreamingResponse:
    """Download PDF/Excel/JSON files for all selected reports compressed in a ZIP archive."""
    logger_report.info("Zip download request for %d cases", len(row_ids))
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for row_id in row_ids:
            record = storage.get_case(row_id)
            if not record:
                continue
            report = record.get("report")
            case_id = record.get("case_id") or row_id
            if not report:
                logger_report.warning("Skipping ZIP entry for case %s: Report is empty (extraction failed).", case_id)
                continue
            
            # PDF
            try:
                pdf_bytes = report_mod.to_pdf(report)
                zip_file.writestr(f"Report_{case_id}.pdf", pdf_bytes)
            except Exception as e:
                logger_report.exception("Failed to add PDF to zip for %s: %s", case_id, e)
            
            # Excel
            try:
                xlsx_bytes = report_mod.to_excel(report)
                zip_file.writestr(f"Report_{case_id}.xlsx", xlsx_bytes)
            except Exception as e:
                logger_report.exception("Failed to add Excel to zip for %s: %s", case_id, e)
            
            # JSON
            try:
                json_bytes = report_mod.to_json(report)
                zip_file.writestr(f"Report_{case_id}.json", json_bytes)
            except Exception as e:
                logger_report.exception("Failed to add JSON to zip for %s: %s", case_id, e)
                
    zip_buffer.seek(0)
    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=all_reports.zip"}
    )


def _read_document(data: bytes, name: str) -> str:
    """Extract text from uploaded TXT/PDF/DOCX bytes."""
    lower = name.lower()
    if lower.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    if lower.endswith(".docx"):
        import docx
        document = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in document.paragraphs)
    return data.decode("utf-8", errors="replace")
