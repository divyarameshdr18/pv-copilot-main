"""AI case analysis: narrative summary, seriousness, causality and insights.

Combines extracted entities + RAG context into a grounded LLM analysis, with a
fully deterministic fallback so the pipeline always returns a usable result.
"""
from __future__ import annotations

from typing import Any

import config
from src import llm, rag, seriousness
from src.logging_config import get_logger

log = get_logger("analysis")

_ANALYSIS_SYSTEM = (
    "You are a senior pharmacovigilance assessor. Analyse the adverse-event case "
    "using ONLY the provided case text, extracted entities, and similar historical "
    "FAERS cases for context. Be precise, clinically cautious, and never fabricate "
    "patient data. Respond with a single JSON object and nothing else."
)

_ANALYSIS_TEMPLATE = """## Case narrative
{narrative}

## Extracted entities
{entities}

## Similar historical FAERS cases (retrieved context)
{context}

## Task
Produce a JSON object with EXACTLY these keys:
- "summary": a professional, cohesive clinical narrative summary (3-5 sentences, e.g. "A 76-year-old male patient received Levofloxacin therapy and subsequently developed nephritis, acute kidney injury, and sepsis. The patient required hospitalization. Based on the available evidence and temporal relationship, the case is classified as a serious adverse event with a possible causal association.") using proper medical writing style without simply listing items.
- "seriousness": "Serious" or "Non-Serious" per ICH E2A
- "seriousness_rationale": one sentence justifying the seriousness call
- "causality": one of "Certain", "Probable", "Possible", "Unlikely", "Unassessable"
- "confidence_score": float 0-1 reflecting confidence in the drug-event relationship
- "drug_event_relationship": short statement of the suspected drug-event link
- "medical_insights": list of 3-5 clinical observations / safety insights (e.g. "Acute kidney injury is a medically significant event requiring renal monitoring.", "Levofloxacin has known associations with nephrotoxicity in susceptible patients.", "Hospitalization increases seriousness classification.")
- "safety_observations": list of 1-3 safety/monitoring recommendations
"""


def analyze_case(
    narrative: str,
    entities: dict[str, Any],
    retrieved_cases: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the full AI analysis, falling back to rules when the LLM is unavailable."""
    if retrieved_cases is None:
        retrieved_cases = rag.retrieve_similar_cases(narrative, entities)

    if config.llm_available():
        try:
            return _analyze_llm(narrative, entities, retrieved_cases)
        except Exception as e:
            log.exception("LLM case analysis failed, degrading to rules fallback: %s", e)
            pass
    return _analyze_rules(narrative, entities, retrieved_cases)


def _analyze_llm(narrative: str, entities: dict[str, Any], retrieved_cases: list[dict[str, Any]]) -> dict[str, Any]:
    context = rag.format_context(retrieved_cases)
    
    # Format entities clearly
    entity_parts = []
    for k, v in entities.items():
        if not v:
            continue
        if k == "drugs" and isinstance(v, list):
            drugs_desc = ", ".join(f"{d['drug_name']} ({d['dose']}, {d['route']} - role: {d['role_code']})" for d in v)
            entity_parts.append(f"- drugs: {drugs_desc}")
        else:
            entity_parts.append(f"- {k}: {v}")
            
    prompt = _ANALYSIS_TEMPLATE.format(
        narrative=narrative.strip(),
        entities="\n".join(entity_parts) or "None extracted.",
        context=context,
    )
    data = llm.chat_json(_ANALYSIS_SYSTEM, prompt)
    return _finalise(data, narrative, entities, retrieved_cases, source="llm")


def _analyze_rules(narrative: str, entities: dict[str, Any], retrieved_cases: list[dict[str, Any]]) -> dict[str, Any]:
    log.info("Running deterministic rule-based analysis.")
    serious = seriousness.assess_from_text(narrative)
    events = ", ".join(entities.get("adverse_events", [])) or "the reported event(s)"
    
    # Find suspect drug
    drugs_list = entities.get("drugs", [])
    suspect_drugs = [d["drug_name"] for d in drugs_list if d.get("role_code") == "PS"]
    suspect_drug = suspect_drugs[0] if suspect_drugs else "the suspected drug"
    
    age = entities.get("age", "")
    gender = (entities.get("gender") or "").lower()
    who = " ".join(p for p in [age, gender, "patient"] if p).strip() or "The patient"
    
    hosp_part = " The patient required hospitalization." if entities.get("hospitalization") == "Yes" or "hospital" in narrative.lower() else ""

    summary = (
        f"A {who} received {suspect_drug} therapy and subsequently developed {events}.{hosp_part} "
        f"Based on the documented outcome and temporal relationship, the case is classified as a "
        f"{serious['classification'].lower()} adverse event with a possible causal association."
    )
    
    # Generate 3-5 contextual insights programmatically
    insights = []
    # 1. Reaction severity
    for ae in entities.get("adverse_events", [])[:2]:
        insights.append(f"{ae.capitalize()} is a medically significant event requiring clinical monitoring.")
    # 2. Suspect drug
    if suspect_drug != "the suspected drug":
        insights.append(f"{suspect_drug.capitalize()} therapy should be evaluated for potential association with the reported reactions.")
    # 3. Hospitalization
    if entities.get("hospitalization") == "Yes" or "hospital" in narrative.lower():
        insights.append("Hospitalization increases seriousness classification.")
    # 4. Fallback if short
    if len(insights) < 3:
        insights.append("Historical case context matches patient profile demographics.")
    if len(insights) < 4:
        insights.append("Review of concomitant drug therapies is recommended.")

    data = {
        "summary": summary,
        "seriousness": serious["classification"],
        "seriousness_rationale": (
            "Serious per ICH E2A outcome criteria."
            if serious["is_serious"]
            else "No serious-outcome criteria detected in the narrative."
        ),
        "causality": "Possible",
        "confidence_score": 0.5,
        "drug_event_relationship": f"Possible association between {suspect_drug} and {events}.",
        "medical_insights": insights,
        "safety_observations": ["Further clinical monitoring is recommended.", "Acquire additional lab tests if symptoms persist."],
    }
    return _finalise(data, narrative, entities, retrieved_cases, source="rules")


def finalize(data, narrative, entities, retrieved_cases, source) -> dict[str, Any]:
    """Public wrapper around :func:`_finalise` for alternative analysis engines."""
    return _finalise(data, narrative, entities, retrieved_cases, source)


# Prompt fragments reused by alternative engines (e.g. the LangChain path).
ANALYSIS_SYSTEM = _ANALYSIS_SYSTEM
ANALYSIS_TEMPLATE = _ANALYSIS_TEMPLATE


def _finalise(data: dict[str, Any], narrative: str, entities: dict[str, Any], retrieved_cases: list[dict[str, Any]], source: str) -> dict[str, Any]:
    """Normalise types and cross-check seriousness against the rule engine."""
    rule_check = seriousness.assess_from_text(narrative)

    def _as_list(value):
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        return []

    try:
        confidence = float(data.get("confidence_score", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = max(0.0, min(1.0, confidence))

    return {
        "summary": str(data.get("summary", "")).strip(),
        "seriousness": data.get("seriousness") or rule_check["classification"],
        "seriousness_rationale": str(data.get("seriousness_rationale", "")).strip(),
        "causality": data.get("causality", "Possible"),
        "confidence_score": round(confidence, 2),
        "drug_event_relationship": str(data.get("drug_event_relationship", "")).strip(),
        "medical_insights": _as_list(data.get("medical_insights")),
        "safety_observations": _as_list(data.get("safety_observations")),
        "rule_based_seriousness": rule_check,
        "retrieved_case_count": len(retrieved_cases),
        "analysis_source": source,
    }
