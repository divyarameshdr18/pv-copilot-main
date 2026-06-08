"""End-to-end analysis orchestration shared by the API and the Streamlit UI.

Features:
- Document splitting into separate patient narratives (multi-patient support).
- Parallel case processing using ThreadPoolExecutor for speed optimization (sub-8s).
- SQLite persistence of every case report.
"""
from __future__ import annotations

import concurrent.futures
import re
from typing import Any

from src import analysis as analysis_mod
from src import extraction, rag, rag_langchain, report as report_mod, storage
from src.logging_config import get_logger
from src.settings_store import load_settings

log = get_logger("application")


def split_multi_patient_document(text: str) -> list[str]:
    """Split a combined clinical report into individual patient narrative segments.
    
    Splitting occurs whenever Case ID, Patient ID, or Primary ID keywords are found.
    """
    # Regex matching: Patient ID, Patient 1, Case ID, Case 1, Primary ID, Primary 1
    pattern = r"(?i)\b(?:patient|case|primary)\s*(?:id|#|\d+)\b"
    matches = list(re.finditer(pattern, text))
    if not matches:
        return [text]

    chunks: list[str] = []
    start_pos = 0
    for i in range(len(matches)):
        end_pos = matches[i].start()
        # If there's preceding header text before the first match, capture it
        if i == 0 and end_pos > 50:
            header = text[start_pos:end_pos].strip()
            if header:
                chunks.append(header)
                
        chunk_start = matches[i].start()
        chunk_end = matches[i+1].start() if i + 1 < len(matches) else len(text)
        chunk_text = text[chunk_start:chunk_end].strip()
        if chunk_text:
            chunks.append(chunk_text)
            
    return chunks if chunks else [text]


def run_analysis_multi(
    document_text: str,
    *,
    case_id_base: str = "PV-DRAFT",
    report_date: str = "",
    source: str = "manual",
    file_path: str | None = None,
    file_name: str | None = None,
    source_documents: list[str] | None = None,
    settings: dict[str, Any] | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Split the text and run analysis concurrently for each patient case."""
    settings = settings or load_settings()
    model_key = settings.get("embedding_model", "minilm")
    backend = settings.get("vector_backend", "faiss")
    engine = settings.get("rag_engine", "Native")
    
    narratives = split_multi_patient_document(document_text)
    num_cases = len(narratives)
    
    log.info("Analyze start | Multi-case detected | narratives=%d | model=%s", num_cases, model_key)
    
    stats = {
        "documents_processed": 1,
        "cases_found": num_cases,
        "reports_generated": num_cases,
    }
    
    reports: list[dict[str, Any]] = []

    def _process_single(idx: int, narrative_text: str) -> dict[str, Any]:
        # 1. Extract Entities
        entities = extraction.extract_entities(narrative_text)
        
        # Clean invalid placeholder words
        invalid_words = {"submitted", "from", "unknown", "not reported", "not specified", ""}
        
        p_id_str = str(entities.get("patient_id", "")).strip()
        c_id_str = str(entities.get("case_id", "")).strip()
        if p_id_str.lower() in invalid_words:
            entities["patient_id"] = "Unknown"
        if c_id_str.lower() in invalid_words:
            entities["case_id"] = ""
            
        p_id = entities.get("patient_id")
        c_id = entities.get("case_id")
        assigned_case_id = c_id or p_id or f"{case_id_base}-{idx+1}"

        # Retrieve entities for validation
        drugs = entities.get("drugs", [])
        reactions = entities.get("adverse_events", [])
        
        # Root Cause Analysis (RCA) logging to analysis.log
        logger_analysis = get_logger("analysis")
        logger_analysis.info("=== ROOT CAUSE ANALYSIS - CASE %d ===", idx + 1)
        logger_analysis.info("1. Raw Input Text: %s", narrative_text)
        logger_analysis.info("2. Extracted Entities: %s", entities)
        logger_analysis.info("3. Extracted Drugs: %s", drugs)
        logger_analysis.info("4. Extracted Reactions: %s", reactions)
        logger_analysis.info("5. Extracted Outcomes: Hospitalization=%s, Death=%s, Disability=%s, Outcome=%s",
                             entities.get("hospitalization"), entities.get("death"), entities.get("disability"), entities.get("outcome"))

        # Validation Checks
        has_valid_drugs = len(drugs) > 0 and any(str(d.get("drug_name", "")).lower() not in invalid_words for d in drugs)
        has_valid_reactions = len(reactions) > 0 and any(str(r).lower() not in invalid_words for r in reactions)

        if not has_valid_drugs:
            logger_analysis.error("Validation Error: Drug count is 0 or contains invalid placeholders.")
        if not has_valid_reactions:
            logger_analysis.error("Validation Error: Reaction count is 0 or contains invalid placeholders.")

        if not has_valid_drugs or not has_valid_reactions:
            logger_analysis.error("Extraction failed: Stopping report generation for Case %d.", idx + 1)
            logger_analysis.info("6. Final Structured Report: [None - Stopped due to validation failure]")
            # Stop report generation and return error structure
            return {
                "id": None,
                "case_id": assigned_case_id,
                "error": "Extraction failed: No valid drugs or reactions extracted from the case narrative.",
                "entities": entities,
                "retrieved": [],
                "analysis": {},
                "report": None
            }
        
        # 2. RAG Retrieval
        if engine == "LangChain" and rag_langchain.langchain_available():
            lc = rag_langchain.analyze_case_langchain(
                narrative_text, entities, model_key=model_key, backend=backend
            )
            retrieved, analysis = lc["retrieved"], lc["analysis"]
        else:
            retrieved = rag.retrieve_similar_cases(
                narrative_text, entities, model_key=model_key, backend=backend
            )
            # 3. AI Analysis
            analysis = analysis_mod.analyze_case(narrative_text, entities, retrieved)

        # 4. PV Report Compilation
        report = report_mod.build_report(
            entities,
            analysis,
            case_id=assigned_case_id,
            report_date=report_date,
            retrieved_cases=retrieved,
            source_documents=source_documents or [file_name] if file_name else ["Patient narrative"],
        )

        logger_analysis.info("6. Final Structured Report: %s", report)

        # 5. Persist to SQLite
        row_id = None
        if persist:
            try:
                row_id = storage.save_case(
                    prompt=narrative_text,
                    entities=entities,
                    analysis=analysis,
                    report=report,
                    source=source,
                    file_path=file_path,
                    file_name=file_name,
                    settings=settings,
                )
            except Exception as exc:
                log.exception("Failed to persist case %d: %s", idx, exc)

        return {
            "id": row_id,
            "case_id": assigned_case_id,
            "entities": entities,
            "retrieved": retrieved,
            "analysis": analysis,
            "report": report,
        }

    # Execute narrative analysis concurrently to optimize speed (ThreadPoolExecutor)
    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = {executor.submit(_process_single, i, text): i for i, text in enumerate(narratives)}
        for future in concurrent.futures.as_completed(futures):
            try:
                res = future.result()
                reports.append(res)
            except Exception as exc:
                log.exception("Task threw an exception: %s", exc)

    # Sort reports based on Case ID to preserve logical order
    reports.sort(key=lambda r: r.get("case_id", ""))

    log.info("Analyze done | cases processed=%d", len(reports))
    return {
        "stats": stats,
        "reports": reports,
    }


def run_analysis(
    narrative: str,
    *,
    case_id: str = "PV-DRAFT-0001",
    report_date: str = "",
    source: str = "manual",
    file_path: str | None = None,
    file_name: str | None = None,
    source_documents: list[str] | None = None,
    settings: dict[str, Any] | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Single-patient backwards compatibility wrapper around run_analysis_multi."""
    res = run_analysis_multi(
        narrative,
        case_id_base=case_id,
        report_date=report_date,
        source=source,
        file_path=file_path,
        file_name=file_name,
        source_documents=source_documents,
        settings=settings,
        persist=persist,
    )
    if res["reports"]:
        # Return first report mapped to old single-patient interface
        rep = res["reports"][0]
        out = {
            "id": rep["id"],
            "entities": rep["entities"],
            "retrieved": rep["retrieved"],
            "analysis": rep["analysis"],
            "report": rep["report"],
            "settings": settings or load_settings(),
        }
        if "error" in rep:
            out["error"] = rep["error"]
        return out
    return {}
