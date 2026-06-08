"""Pharmacovigilance AI Copilot — Streamlit UI (Analyze Page).

Primary case processing landing page supporting multi-patient report splitting,
active upload metrics, paging navigation, search filtering, and document downloads.
"""
from __future__ import annotations

import io
import re
import zipfile
import streamlit as st

import config
from src import report as report_mod, storage, vector_store
from src.pipeline import run_analysis_multi
from src.settings_store import load_settings
from src.ui_theme import inject_theme, hero

st.set_page_config(page_title="PV Copilot · Analyze", page_icon="💊", layout="wide")
inject_theme()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def read_upload(uploaded_file) -> tuple[str, bytes]:
    """Return (extracted_text, raw_bytes) for a TXT/PDF/DOCX upload."""
    name = uploaded_file.name.lower()
    data = uploaded_file.read()
    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            return "\n".join((p.extract_text() or "") for p in reader.pages), data
        except Exception as exc:
            st.error(f"Could not read PDF: {exc}")
            return "", data
    if name.endswith(".docx"):
        try:
            import docx
            document = docx.Document(io.BytesIO(data))
            return "\n".join(p.text for p in document.paragraphs), data
        except Exception as exc:
            st.error(f"Could not read DOCX: {exc}")
            return "", data
    return data.decode("utf-8", errors="replace"), data


# --------------------------------------------------------------------------- #
# Sidebar — compact status
# --------------------------------------------------------------------------- #
settings = load_settings()
with st.sidebar:
    st.markdown("### ⚙️ Active configuration")
    st.markdown(
        f"- **LLM:** {'Groq · ' + config.GROQ_MODEL if config.llm_available() else 'rule-based fallback'}\n"
        f"- **Vector DB:** `faiss` (CPU)\n"
        f"- **Embedding:** `{settings.get('embedding_model', 'minilm')}`\n"
        f"- **RAG engine:** `{settings.get('rag_engine', 'Native')}`\n"
        f"- **Top-K:** `{settings.get('top_k', 3)}`"
    )
    if settings.get("embedding_model", "minilm") not in vector_store.available_models():
        st.warning(
            f"No `{settings.get('embedding_model', 'minilm')}` index built in FAISS. "
            "Build it or switch on the **Settings** page."
        )
    st.caption("Change these on the **Settings** page →")
    st.divider()
    st.metric("Total Cases in History", storage.count_cases())
    st.caption("FDA FAERS 2026Q1 · decision-support only, not a medical device.")


# --------------------------------------------------------------------------- #
# Main Layout
# --------------------------------------------------------------------------- #
hero("Analyze an Adverse Event Case",
     "Extract safety entities, retrieve similar FAERS cases, and generate a "
     "structured PV report with AI seriousness & causality.")

with st.form("case_form"):
    col_text, col_meta = st.columns([3, 1])
    with col_text:
        narrative = st.text_area(
            "Adverse event narrative", height=180,
            placeholder="e.g. A 45-year-old female experienced severe skin rash and "
            "fever after taking Amoxicillin 500 mg orally for a bacterial infection. "
            "She was hospitalized and the drug was discontinued.",
        )
        uploaded = st.file_uploader(
            "...or upload a case document (TXT, PDF, DOCX) — stored locally",
            type=["txt", "pdf", "docx"],
        )
    with col_meta:
        case_id = st.text_input("Case ID Base", value="PV-2026-00125")
        report_date = st.text_input("Report Date", value="06-Jun-2026")
        st.caption("Results are saved to the local case history.")

    submitted = st.form_submit_button("🔬 Analyze Case", type="primary",
                                      use_container_width=True)

if submitted:
    text = narrative.strip()
    src_kind, fpath, fname, raw = "manual", None, None, None
    if uploaded is not None and not text:
        text, raw = read_upload(uploaded)
        text = text.strip()
        if text:
            st.info(f"Loaded {len(text):,} characters from **{uploaded.name}**.")
            src_kind, fname = "upload", uploaded.name

    if not text:
        st.warning("Please enter an adverse-event narrative or upload a document.")
        st.stop()

    if src_kind == "upload" and raw is not None:
        fpath = storage.save_upload(raw, fname)

    with st.status("Running pharmacovigilance pipeline...", expanded=True) as status_indicator:
        st.write("Splitting documents, running concurrent extraction, hybrid search, AI analysis...")
        result = run_analysis_multi(
            text,
            case_id_base=case_id,
            report_date=report_date,
            source=src_kind,
            file_path=fpath,
            file_name=fname,
            source_documents=[fname] if fname else ["Patient narrative (manual entry)"],
            settings=settings,
        )
        status_indicator.update(label="Analysis complete", state="complete", expanded=False)
    st.session_state["results"] = result
    st.session_state["active_idx"] = 0  # reset page index


# --------------------------------------------------------------------------- #
# Paging and Stats Results Display
# --------------------------------------------------------------------------- #
results = st.session_state.get("results")
if results:
    reports = results.get("reports", [])
    stats = results.get("stats", {})
    
    st.divider()
    
    # 1. Current Upload Statistics
    st.markdown("### 📊 Current Upload Statistics")
    c1, c2, c3 = st.columns(3)
    c1.metric("Documents Processed", stats.get("documents_processed", 0))
    c2.metric("Cases Found", stats.get("cases_found", 0))
    c3.metric("Reports Generated", stats.get("reports_generated", 0))
    
    if not reports:
        st.info("No patient cases found in the uploaded text.")
        st.stop()
        
    st.divider()

    # 2. Search filtering (local upload only)
    search_query = st.text_input("🔍 Search within current uploaded reports (filters by Patient ID or Case ID):")
    
    filtered_reports = []
    for r in reports:
        p_id = str(r["entities"].get("patient_id", ""))
        case_id_val = str(r["report"]["case_information"].get("Case ID", "")) if r.get("report") else str(r.get("case_id", ""))
        if not search_query or (search_query.lower() in p_id.lower()) or (search_query.lower() in case_id_val.lower()):
            filtered_reports.append(r)
            
    if not filtered_reports:
        st.info("No reports match your search criteria.")
    else:
        # Pager bounds check
        if "active_idx" not in st.session_state:
            st.session_state["active_idx"] = 0
        st.session_state["active_idx"] = min(st.session_state["active_idx"], len(filtered_reports) - 1)
        st.session_state["active_idx"] = max(st.session_state["active_idx"], 0)
        
        active_idx = st.session_state["active_idx"]
        curr_case = filtered_reports[active_idx]
        
        # 3. Patient Report Viewer navigation bar
        p_prev, p_info, p_next = st.columns([1, 2, 1])
        with p_prev:
            if st.button("⬅️ Previous Patient", disabled=(active_idx == 0), key="btn_prev"):
                st.session_state["active_idx"] -= 1
                st.rerun()
        with p_info:
            st.markdown(f"<h3 style='text-align: center; margin: 0;'>Patient Report {active_idx + 1} of {len(filtered_reports)}</h3>", unsafe_allow_html=True)
        with p_next:
            if st.button("Next Patient ➡️", disabled=(active_idx == len(filtered_reports) - 1), key="btn_next"):
                st.session_state["active_idx"] += 1
                st.rerun()
                
        # 4. Detailed Report rendering
        if curr_case.get("error"):
            st.error(curr_case["error"])
            st.info("Please ensure that your case narrative contains valid drug names and reactions/symptoms to successfully generate a structured report.")
        else:
            rep_dict = curr_case["report"]
            ent_dict = curr_case["entities"]
            ana_dict = curr_case["analysis"]
            ret_list = curr_case["retrieved"]
            
            # Section 10: Final Classification (Header Banner)
            st.success(rep_dict["final_classification"])
            
            st.subheader("Clinical Case Information")
            col_case, col_pat = st.columns(2)
            with col_case:
                st.markdown("**1. Case Information**")
                st.table({"Field": list(rep_dict["case_information"].keys()),
                          "Value": [report_mod._cell(v) for v in rep_dict["case_information"].values()]})
            with col_pat:
                st.markdown("**2. Patient Information**")
                st.table({"Field": list(rep_dict["patient_information"].keys()),
                          "Value": [report_mod._cell(v) for v in rep_dict["patient_information"].values()]})

            st.markdown("**3. Suspected Drug Information**")
            st.dataframe(rep_dict["suspected_drugs"], hide_index=True, use_container_width=True)

            st.markdown("**4. All Drug Information**")
            st.dataframe(rep_dict["all_drugs"], hide_index=True, use_container_width=True)

            st.markdown("**5. Adverse Event Details**")
            st.table({"Field": list(rep_dict["adverse_event_details"].keys()),
                      "Value": [report_mod._cell(v) for v in rep_dict["adverse_event_details"].values()]})

            st.markdown("**6. Narrative Summary**")
            st.info(rep_dict["narrative_summary"])

            st.markdown("**7. Seriousness Assessment**")
            st.table({"Field": list(rep_dict["seriousness_assessment"].keys()),
                      "Value": [report_mod._cell(v) for v in rep_dict["seriousness_assessment"].values()]})

            st.markdown("**8. Causality Assessment**")
            st.table({"Field": list(rep_dict["causality_assessment"].keys()),
                      "Value": [report_mod._cell(v) for v in rep_dict["causality_assessment"].values()]})

            st.markdown("**9. Safety Insights**")
            for item in rep_dict["ai_safety_insights"] or ["None generated."]:
                st.markdown(f"- {item}")

            st.markdown(f"**📚 Similar Historical FAERS Cases ({len(ret_list)})**")
            if not ret_list:
                st.info("No similar cases retrieved from FAISS database.")
            for i, case in enumerate(ret_list, start=1):
                with st.expander(f"Case {i} — id: {case.get('case_id', '?')} (similarity {case.get('similarity', 0):.2f})"):
                    st.write(case.get("text", ""))

            # 5. Downloads
            st.divider()
            st.markdown("### ⬇️ Download Current Report")
            raw_case_id = rep_dict["case_information"].get("Case ID") or "PV-report"
            safe_case_id = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw_case_id)).strip("_") or "PV-report"
            
            d1, d2, d3 = st.columns(3)
            d1.download_button(
                "📄 Download PDF", report_mod.to_pdf(rep_dict),
                file_name=f"{safe_case_id}.pdf", mime="application/pdf",
                use_container_width=True
            )
            d2.download_button(
                "📊 Download Excel", report_mod.to_excel(rep_dict),
                file_name=f"{safe_case_id}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )
            d3.download_button(
                "🧾 Download JSON", report_mod.to_json(rep_dict),
                file_name=f"{safe_case_id}.json", mime="application/json",
                use_container_width=True
            )
        
        # Download All ZIP button
        st.markdown("### 🗄️ Batch Export")
        zip_buffer = io.BytesIO()
        valid_reports_to_zip = [r for r in filtered_reports if r.get("report")]
        if valid_reports_to_zip:
            with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
                for rep_idx, report_item in enumerate(valid_reports_to_zip):
                    r_dict = report_item["report"]
                    c_id_val = r_dict["case_information"].get("Case ID") or f"case_{rep_idx}"
                    # Add PDF
                    zip_file.writestr(f"Report_{c_id_val}.pdf", report_mod.to_pdf(r_dict))
                    # Add Excel
                    zip_file.writestr(f"Report_{c_id_val}.xlsx", report_mod.to_excel(r_dict))
                    # Add JSON
                    zip_file.writestr(f"Report_{c_id_val}.json", report_mod.to_json(r_dict))
            
            st.download_button(
                "🗃️ Download All Reports (ZIP)", zip_buffer.getvalue(),
                file_name="all_patient_reports.zip", mime="application/zip",
                use_container_width=True
            )
        else:
            st.info("No valid reports generated to export.")
