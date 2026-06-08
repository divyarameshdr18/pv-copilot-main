"""Pharmacovigilance entity extraction.

Two strategies share one output schema:
* :func:`extract_entities_llm` — Groq-powered structured extraction (preferred).
* :func:`extract_entities_rules` — deterministic vocabulary + regex matcher fallback.
"""
from __future__ import annotations

import re
from typing import Any

import config
from src import seriousness
from src.dictionaries import load_vocabularies
from src.logging_config import get_logger

log = get_logger("analysis")


# Canonical entity schema returned by every extractor
EMPTY_ENTITIES: dict[str, Any] = {
    "patient_id": "Unknown",
    "case_id": "",
    "age": "Unknown",
    "gender": "Unknown",
    "weight": "Unknown",
    "medical_history": "Not reported",
    "drugs": [],  # list of dicts: {"drug_name": "", "route": "", "dose": "", "role_code": ""}
    "adverse_events": [],
    "hospitalization": "No",
    "death": "No",
    "disability": "No",
    "outcome": "Unknown",
    "seriousness": "Non-Serious",
}

# Heuristics Regex matchers - strict ID identifiers to avoid capturing random words
_PATIENT_ID_RE = re.compile(
    r"\b(?:patient|pt)[- ]*(?:id|#|no|num|number|ref|reference|identifier)?[:\-\s]+([A-Za-z0-9_-]+)\b", 
    re.I
)
_CASE_ID_RE = re.compile(
    r"\b(?:case|report)[- ]*(?:id|#|no|num|number|ref|reference|identifier)?[:\-\s]+([A-Za-z0-9_-]+)\b", 
    re.I
)

_INVALID_IDS = {
    "from", "submitted", "received", "developed", "reported", "suffered", "complained",
    "patient", "case", "report", "the", "a", "an", "was", "is", "at", "by", "for", "with",
    "in", "on", "to", "of", "and", "or", "but", "not", "no", "yes", "unknown", "reported",
    "he", "she", "it", "they", "this", "that", "these", "those", "who", "whom", "whose"
}

_COMMON_DRUGS = {
    "levofloxacin", "amoxicillin", "aspirin", "ibuprofen", "acetaminophen", "paracetamol",
    "metformin", "atorvastatin", "lisinopril", "albuterol", "amlodipine", "omeprazole",
    "gabapentin", "losartan", "sertraline", "furosemide", "trazodone", "valsartan",
    "duloxetine", "escitalopram", "ranitidine", "simvastatin", "fluticasone", "warfarin",
    "clopidogrel", "prednisone", "ciprofloxacin", "azithromycin", "doxycycline", "penicillin",
    "ceftriaxone", "piperacillin", "tazobactam", "meropenem", "vancomycin", "linezolid"
}

_COMMON_REACTIONS = {
    "acute kidney injury", "kidney injury", "nephritis", "sepsis", "skin rash", "rash",
    "fever", "diarrhea", "nausea", "vomiting", "headache", "dizziness", "anaphylaxis",
    "hives", "itching", "hypotension", "hypertension", "tachycardia", "bradycardia",
    "myocardial infarction", "stroke", "hepatotoxicity", "liver failure", "neutropenia",
    "thrombocytopenia", "anemia", "pancytopenia", "cardiac arrest", "dyspnea", "bronchospasm"
}

_OUTCOME_MAP = {
    "HO": "Hospitalization",
    "OT": "Other Medically Important Condition",
    "DE": "Death",
    "LT": "Life Threatening",
}

_AGE_RE = re.compile(r"\b(\d{1,3})[\s-]*(?:year|yr|y/o|yo|years?)[\s-]*(?:old)?\b", re.I)
_GENDER_RE = re.compile(r"\b(male|female|man|woman|boy|girl|m/|f/)\b", re.I)
_DOSE_RE = re.compile(r"\b(\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units?|iu))\b", re.I)
_ROUTE_RE = re.compile(
    r"\b(oral|intravenous|iv|subcutaneous|intramuscular|im|topical|inhaled|intravenously|orally|subq)\b",
    re.I,
)
_WEIGHT_RE = re.compile(r"\b(\d{1,3}(?:\.\d+)?)\s*(kg|kilograms?|lbs?|pounds?)\b", re.I)

# Outcome indicators for rules fallback
_HOSP_RE = re.compile(r"\b(hospital|admit|hospitalis|hospit|ho\b)\b", re.I)
_DEATH_RE = re.compile(r"\b(death|died|fatal|decease|de\b)\b", re.I)
_DISAB_RE = re.compile(r"\b(disabil|handicap|incapacit|permanent damage|ds\b)\b", re.I)

# Drug and reaction matcher regexes
_DRUG_PATTERNS = [
    re.compile(r"\b(?:drug\s*name|medication|drug|suspect|suspected drug|suspected medication)[:\-\s]+([A-Za-z0-9_-]+)\b", re.I),
    re.compile(r"\b(?:received|treated with|receiving|taking|administered|prescribed|on)\s+([A-Za-z0-9_-]+)\b", re.I),
]

_REACTION_PATTERNS = [
    re.compile(
        r"\b(?:experienced|developed|reported|suffered|suffered\s+from|complained\s+of|presented\s+with|developed\s+an?|experienced\s+an?|admitted\s+with|hospitalized\s+with)\s+([^.\n]+)",
        re.I
    ),
]

_EXTRACTION_SYSTEM = (
    "You are a clinical pharmacovigilance entity-extraction engine. "
    "Extract structured drug-safety entities from the adverse-event text. "
    "Only use information present in the text; never invent values. "
    "Respond with a single JSON object and nothing else."
)

_EXTRACTION_TEMPLATE = """Extract the following fields from the adverse event text.
Return JSON with EXACTLY these keys:
- "patient_id": patient identifier if stated (string, "Unknown" if unknown)
- "case_id": case report identifier if stated (string, "" if unknown)
- "age": patient age with unit if stated (string, "Unknown" if unknown)
- "gender": "Male", "Female", or "Unknown" if unknown
- "weight": patient weight with unit if stated (string, "Unknown" if unknown)
- "medical_history": patient's past medical history, comorbidities, or preexisting conditions (string, "Not reported" if unknown)
- "drugs": list of ALL drugs mentioned in the text. Each drug must be an object with EXACTLY these keys:
    * "drug_name": brand name or chemical name of the drug
    * "route": route of administration, e.g. "Oral", "Intravenous", "Subcutaneous" (string, "Not reported" if unknown)
    * "dose": dosage, e.g. "10 mg", "500 mg daily" (string, "Not reported" if unknown)
    * "role_code": safety role code of this drug, must be EXACTLY one of:
        - "PS" (Primary Suspect - the drug suspected of causing the adverse event)
        - "SS" (Secondary Suspect - secondary drug suspected of contributing)
        - "C" (Concomitant - drug taken at the same time but not suspected)
        - "I" (Interacting - drug suspected of interacting with the primary drug)
- "adverse_events": list of adverse events / reactions / clinical symptoms experienced by the patient (list of strings)
- "hospitalization": "Yes" if patient was hospitalized or required initial/prolonged hospitalization, otherwise "No"
- "death": "Yes" if patient died, otherwise "No"
- "disability": "Yes" if patient experienced disability or permanent impairment, otherwise "No"
- "outcome": final outcome of the adverse event, e.g. "Recovered", "Recovering", "Not recovered", "Fatal" (string, "Unknown" if unknown)
- "seriousness": "Serious" or "Non-Serious" based on outcome criteria (hospitalization, death, disability, life-threatening) per ICH E2A

Adverse event text:
\"\"\"{text}\"\"\""""


def extract_entities(text: str) -> dict[str, Any]:
    """Extract entities using the LLM when available, else the rule-based path."""
    if config.llm_available():
        try:
            return extract_entities_llm(text)
        except Exception as e:
            log.exception("LLM extraction failed, degrading to rule-based fallback: %s", e)
            pass
    return extract_entities_rules(text)


def extract_entities_llm(text: str) -> dict[str, Any]:
    from src import llm

    data = llm.chat_json(_EXTRACTION_SYSTEM, _EXTRACTION_TEMPLATE.format(text=text))
    return _coerce(data, text)


def extract_entities_rules(text: str) -> dict[str, Any]:
    log.info("Running deterministic rule-based entity extraction.")
    drug_vocab_loaded, reac_vocab_loaded = load_vocabularies()
    # Merge loaded vocabularies with robust PV default dictionaries
    drug_vocab = list(set(drug_vocab_loaded) | {d.title() for d in _COMMON_DRUGS})
    reac_vocab = list(set(reac_vocab_loaded) | {r.title() for r in _COMMON_REACTIONS})
    
    lower = (text or "").lower()

    # Match vocabularies
    drugs_matched = _match_vocab(lower, drug_vocab, limit=10)
    events = _match_vocab(lower, reac_vocab, limit=15)

    # Heuristic Regex Matching for IDs (Stricter validation with blacklist check)
    patient_id = "Unknown"
    if (m := _PATIENT_ID_RE.search(text)):
        val = m.group(1).strip()
        if val.lower() not in _INVALID_IDS:
            patient_id = val

    case_id = ""
    if (m := _CASE_ID_RE.search(text)):
        val = m.group(1).strip()
        if val.lower() not in _INVALID_IDS:
            case_id = val
    
    # Heuristics for drugs
    for pattern in _DRUG_PATTERNS:
        for match in pattern.finditer(text):
            val = match.group(1).strip()
            # Clean up stop words
            if val.lower() not in (
                "a", "an", "the", "some", "therapy", "treatment", "daily", 
                "oral", "intravenous", "iv", "mg", "ml", "tablets", "capsules"
            ):
                d_name = val.title()
                if d_name not in drugs_matched:
                    drugs_matched.append(d_name)
                    
    # Heuristics for adverse events
    for pattern in _REACTION_PATTERNS:
        for match in pattern.finditer(text):
            matched_phrase = match.group(1).strip()
            phrases = re.split(r",|;|and\b", matched_phrase)
            for p in phrases:
                clean_p = p.strip()
                if len(clean_p) > 3 and clean_p.lower() not in (
                    "then", "following", "later", "after", "with", "a", "an", "the", "subsequently"
                ):
                    clean_p = re.sub(r"^[^\w]+|[^\w]+$", "", clean_p)
                    pt = clean_p.title()
                    if pt not in events and len(events) < 15:
                        events.append(pt)

    # Patient Details Regex matching
    age = f"{m.group(1)} years" if (m := _AGE_RE.search(text)) else "Unknown"

    gender = "Unknown"
    if (m := _GENDER_RE.search(lower)):
        token = m.group(1).lower()
        gender = "Female" if token in {"female", "woman", "girl", "f/"} else "Male"

    dosage = m.group(1) if (m := _DOSE_RE.search(text)) else ""
    route = m.group(1).title() if (m := _ROUTE_RE.search(text)) else ""

    weight = f"{m.group(1)} {m.group(2).lower()}" if (m := _WEIGHT_RE.search(text)) else "Unknown"

    # Outcome Mapping
    hospitalization = "Yes" if _HOSP_RE.search(lower) else "No"
    death = "Yes" if _DEATH_RE.search(lower) else "No"
    disability = "Yes" if _DISAB_RE.search(lower) else "No"
    
    outcome_str = "Unknown"
    if death == "Yes" or re.search(r"\bDE\b", text):
        outcome_str = "Death"
    elif re.search(r"\bLT\b", text) or "life-threatening" in lower or "life threatening" in lower:
        outcome_str = "Life Threatening"
    elif hospitalization == "Yes" or re.search(r"\bHO\b", text):
        outcome_str = "Hospitalization"
    elif re.search(r"\bOT\b", text) or "other medically important" in lower or "important medical event" in lower:
        outcome_str = "Other Medically Important Condition"
    elif "recover" in lower:
        outcome_str = "Recovered"

    # Assemble drugs detail list
    drugs_list = []
    for idx, d_name in enumerate(drugs_matched):
        role = "PS" if idx == 0 else "C"
        route_val = route if idx == 0 else "Not reported"
        dose_val = dosage if idx == 0 else "Not reported"
        drugs_list.append({
            "drug_name": d_name,
            "route": route_val,
            "dose": dose_val,
            "role_code": role,
        })

    # Heuristically assess seriousness
    serious_ass = seriousness.assess_from_text(text)
    seriousness_val = serious_ass["classification"]

    entities = dict(EMPTY_ENTITIES)
    entities.update(
        patient_id=patient_id,
        case_id=case_id,
        age=age,
        gender=gender,
        weight=weight,
        drugs=drugs_list,
        adverse_events=events,
        hospitalization=hospitalization,
        death=death,
        disability=disability,
        outcome=outcome_str,
        seriousness=seriousness_val,
    )
    return entities


def _match_vocab(lower_text: str, vocab: list[str], limit: int) -> list[str]:
    """Find vocabulary terms that appear as whole words/phrases in the text."""
    hits: list[str] = []
    seen: set[str] = set()
    for term in vocab:
        t = term.lower()
        if len(t) < 4:
            continue
        if re.search(rf"\b{re.escape(t)}\b", lower_text):
            if t not in seen:
                hits.append(term.title())
                seen.add(t)
        if len(hits) >= limit:
            break
    return hits


def _coerce(data: dict[str, Any], text: str) -> dict[str, Any]:
    """Normalise an LLM dict into the canonical schema with safe types."""
    entities = dict(EMPTY_ENTITIES)
    
    # Copy direct keys
    for key in ("age", "gender", "weight", "medical_history"):
        if key in data and data[key] is not None:
            entities[key] = str(data[key]).strip()
            
    # Stricter cleaning of IDs
    if "patient_id" in data and data["patient_id"] is not None:
        val = str(data["patient_id"]).strip()
        entities["patient_id"] = "Unknown" if val.lower() in _INVALID_IDS else val
    if "case_id" in data and data["case_id"] is not None:
        val = str(data["case_id"]).strip()
        entities["case_id"] = "" if val.lower() in _INVALID_IDS else val

    # Stricter outcome mapping
    if "outcome" in data and data["outcome"] is not None:
        out_val = str(data["outcome"]).strip().upper()
        if out_val in _OUTCOME_MAP:
            entities["outcome"] = _OUTCOME_MAP[out_val]
        else:
            matched = False
            for k, v in _OUTCOME_MAP.items():
                if out_val == k or out_val == v.upper() or out_val == v.upper().replace(" ", ""):
                    entities["outcome"] = v
                    matched = True
                    break
            if not matched:
                entities["outcome"] = str(data["outcome"]).strip()
            
    # Copy Y/N flags
    for key in ("hospitalization", "death", "disability"):
        if key in data and data[key] is not None:
            val = str(data[key]).strip().capitalize()
            entities[key] = "Yes" if val in ("Yes", "True", "Y") else "No"

    # Coerce drugs list
    if "drugs" in data and isinstance(data["drugs"], list):
        coerced_drugs = []
        for d in data["drugs"]:
            if not isinstance(d, dict):
                continue
            drug_name = str(d.get("drug_name", "")).strip()
            if not drug_name:
                continue
            route = str(d.get("route", "")).strip() or "Not reported"
            dose = str(d.get("dose", "")).strip() or "Not reported"
            role_code = str(d.get("role_code", "")).strip().upper()
            if role_code not in ("PS", "SS", "C", "I"):
                role_code = "C"
            
            coerced_drugs.append({
                "drug_name": drug_name,
                "route": route,
                "dose": dose,
                "role_code": role_code
            })
        entities["drugs"] = coerced_drugs

    # Fallback checks if empty
    if not entities["drugs"]:
        old_drug = str(data.get("drug", "")).strip()
        if old_drug:
            entities["drugs"].append({
                "drug_name": old_drug,
                "route": str(data.get("route", "")).strip() or "Not reported",
                "dose": str(data.get("dosage", "")).strip() or "Not reported",
                "role_code": "PS"
            })
            
    # Coerce adverse events list
    raw_aes = data.get("adverse_events", [])
    if isinstance(raw_aes, list):
        entities["adverse_events"] = [str(ae).strip() for ae in raw_aes if str(ae).strip()]
    elif isinstance(raw_aes, str) and raw_aes.strip():
        entities["adverse_events"] = [p.strip() for p in re.split(r"[;,]", raw_aes) if p.strip()]

    # Ensure seriousness
    entities["seriousness"] = str(data.get("seriousness", "Non-Serious")).strip().title()
    if entities["seriousness"] not in ("Serious", "Non-Serious"):
        entities["seriousness"] = "Non-Serious"

    return entities
