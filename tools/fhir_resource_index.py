"""
Static reference index for FHIR R4 resource types and their common search parameters.
Injected into the Query Agent system prompt so the LLM knows what parameters exist.
"""

# Maps resource type → list of (param_name, description) tuples
FHIR_SEARCH_PARAMS = {
    "Patient": [
        ("identifier", "MIMIC subject_id or other patient identifier"),
        ("family", "Family (last) name"),
        ("given", "Given (first) name"),
        ("birthdate", "Date of birth (YYYY-MM-DD)"),
        ("gender", "male | female | other | unknown"),
    ],
    "Observation": [
        ("patient", "Patient FHIR ID (required for patient-scoped queries)"),
        ("code", "LOINC code or system|code (e.g. 2345-7 for glucose)"),
        ("category", "laboratory | vital-signs | imaging | social-history"),
        ("date", "Observation date (supports gt/lt/ge/le prefixes, e.g. ge2150-01-01)"),
        ("status", "final | preliminary | amended | cancelled"),
        ("_sort", "Sort field, prefix with - for descending (e.g. -date)"),
        ("_count", "Max results per page (default 50)"),
    ],
    "Condition": [
        ("patient", "Patient FHIR ID"),
        ("code", "ICD-10 or SNOMED code"),
        ("category", "problem-list-item | encounter-diagnosis"),
        ("clinical-status", "active | resolved | inactive"),
        ("onset-date", "Date condition began"),
    ],
    "Encounter": [
        ("patient", "Patient FHIR ID"),
        ("status", "finished | in-progress | cancelled"),
        ("class", "inpatient | outpatient | emergency"),
        ("date", "Encounter period date (supports gt/lt prefixes)"),
        ("type", "Encounter type code"),
    ],
    "MedicationRequest": [
        ("patient", "Patient FHIR ID"),
        ("status", "active | completed | cancelled | stopped"),
        ("medication", "Medication resource reference or code"),
        ("authoredon", "Date prescription was written"),
    ],
    "MedicationAdministration": [
        ("patient", "Patient FHIR ID"),
        ("medication", "Medication reference or code"),
        ("effective-time", "Administration time (supports gt/lt prefixes)"),
        ("status", "completed | in-progress | not-done"),
    ],
    "MedicationDispense": [
        ("patient", "Patient FHIR ID"),
        ("medication", "Medication reference or code"),
        ("status", "completed | preparation | in-progress"),
        ("whenhandedover", "Date dispensed"),
    ],
    "Medication": [
        ("code", "Drug code (RxNorm, NDC)"),
        ("ingredient-code", "Ingredient code"),
    ],
    "Procedure": [
        ("patient", "Patient FHIR ID"),
        ("code", "CPT or SNOMED procedure code"),
        ("date", "Procedure date (supports gt/lt prefixes)"),
        ("status", "completed | in-progress | not-done"),
    ],
    "Organization": [
        ("name", "Organization name"),
        ("identifier", "Organization identifier"),
    ],
    "Location": [
        ("name", "Location name"),
        ("address", "Address text"),
    ],
}

# Common LOINC codes for MIMIC observations — helps the Query Agent avoid hallucinations
COMMON_LOINC_CODES = {
    "glucose": "2345-7",
    "glucose (serum)": "2345-7",
    "potassium": "2823-3",
    "sodium": "2951-2",
    "creatinine": "2160-0",
    "hemoglobin": "718-7",
    "hematocrit": "4544-3",
    "white blood cell count": "26464-8",
    "platelet count": "26515-7",
    "heart rate": "8867-4",
    "blood pressure systolic": "8480-6",
    "blood pressure diastolic": "8462-4",
    "respiratory rate": "9279-1",
    "oxygen saturation": "59408-5",
    "temperature": "8310-5",
    "weight": "29463-7",
    "height": "8302-2",
    "bmi": "39156-5",
    "ph (blood)": "2744-1",
    "pco2": "2019-8",
    "po2": "2703-7",
    "bicarbonate": "1963-8",
    "bun": "3094-0",
    "calcium": "17861-6",
    "chloride": "2075-0",
    "magnesium": "19123-9",
    "phosphate": "2777-1",
    "albumin": "1751-7",
    "alt": "1742-6",
    "ast": "1920-8",
    "bilirubin total": "1975-2",
    "lactate": "2524-7",
    "troponin": "6598-7",
    "prothrombin time": "5902-2",
    "inr": "34714-6",
}


def get_resource_table_text() -> str:
    """Returns a formatted text table for injection into agent system prompts."""
    lines = ["## FHIR R4 Resource Search Parameters\n"]
    for resource_type, params in FHIR_SEARCH_PARAMS.items():
        lines.append(f"### {resource_type}")
        for param, desc in params:
            lines.append(f"  - `{param}`: {desc}")
        lines.append("")

    lines.append("## Common LOINC Codes for Clinical Observations\n")
    for concept, code in COMMON_LOINC_CODES.items():
        lines.append(f"  - {concept}: `{code}`")

    return "\n".join(lines)
