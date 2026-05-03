"""
Auto-generate a benchmark Q&A dataset from Synthea patient data in HAPI FHIR.

Queries the FHIR server for each patient and derives factual questions with
programmatically-known ground-truth answers and resource IDs.

Question difficulty levels:
  - Easy: single-resource lookup (weight, BMI, heart rate)
  - Medium: filtered counts (active conditions/meds, encounters in a year)
  - Hard: multi-query reasoning (weight trend), component extraction (systolic BP),
           rare labs (HbA1c), observation count vs. latest value

Usage:
    python evaluation/generate_synthea_eval.py
    python evaluation/generate_synthea_eval.py --max-questions 300
"""

import argparse
import json
import os
import sys

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import FHIR_BASE_URL

# Same base URL as tools/fhir_client and run_eval (from .env / default)
FHIR_BASE = FHIR_BASE_URL.rstrip("/")
PATIENT_IDS_PATH = os.path.join(os.path.dirname(__file__), "../data/processed/synthea_patient_ids.json")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "../data/processed/eval_questions_synthea.json")


def fhir_get(path: str, params: dict = None) -> dict:
    r = requests.get(
        f"{FHIR_BASE}/{path}",
        params=params or {},
        headers={"Accept": "application/fhir+json"},
        timeout=30,
    )
    return r.json() if r.ok else {}


def get_patient_resource(fhir_id: str) -> dict:
    return fhir_get(f"Patient/{fhir_id}")


def get_count(resource_type: str, patient_id: str, extra_params: dict = None) -> tuple[int, list[str]]:
    """Return (bundle_total, [resource_ids_from_entries])."""
    params = {"patient": patient_id, "_count": 500}
    if extra_params:
        params.update(extra_params)
    bundle = fhir_get(resource_type, params)
    ids = [
        e["resource"]["id"]
        for e in bundle.get("entry", [])
        if "resource" in e and "id" in e["resource"]
    ]
    total = bundle.get("total", len(ids))
    return total, ids


def get_latest_observation(patient_id: str, loinc_code: str) -> tuple[str | None, str | None]:
    """Return (value_string, resource_id) for the most recent observation with the given LOINC."""
    bundle = fhir_get("Observation", {
        "patient": patient_id,
        "code": loinc_code,
        "_sort": "-date",
        "_count": 1,
    })
    entries = bundle.get("entry", [])
    if not entries:
        return None, None
    resource = entries[0].get("resource", {})
    resource_id = resource.get("id")
    vq = resource.get("valueQuantity", {})
    value = vq.get("value")
    if value is not None:
        return str(round(float(value), 1)), resource_id
    vs = resource.get("valueString")
    if vs:
        return vs, resource_id
    vccc = resource.get("valueCodeableConcept", {})
    if vccc:
        text = vccc.get("text") or (vccc.get("coding", [{}])[0].get("display"))
        return text, resource_id
    return None, resource_id


# Sentinel returned when the FHIR server has no matching data for a question.
# The metrics normalizer maps common model phrasings ("insufficient data", etc.) to this.
NOT_FOUND = "not found"


# ---------------------------------------------------------------------------
# Template helper functions
# ---------------------------------------------------------------------------

def _obs_template(fhir_id: str, loinc: str) -> tuple[str, list[str]]:
    """
    Return (value, [resource_ids]) for the most recent observation.
    Returns (NOT_FOUND, []) when no observation exists — this IS a valid ground-truth
    answer (e.g., patient has never had an HbA1c drawn).
    """
    value, rid = get_latest_observation(fhir_id, loinc)
    if value is None:
        return NOT_FOUND, []
    return value, ([f"Observation/{rid}"] if rid else [])


def _filtered_count_template(
    resource_type: str, fhir_id: str, extra_params: dict
) -> tuple[str, list[str]]:
    """
    Count resources matching a status/code filter.
    Returns "0" when none match — a count of zero is a valid, meaningful answer
    (e.g., patient currently has no active medications).
    """
    total, ids = get_count(resource_type, fhir_id, extra_params)
    return str(total), [f"{resource_type}/{rid}" for rid in ids[:10]]


def _proc_count_template(fhir_id: str) -> tuple[str, list[str]]:
    """
    Count Procedure resources for a patient.
    Returns ("0", []) for patients who have had no procedures — a valid ground truth
    that tests whether the system reads the bundle total (not just assumes data exists).
    """
    total, ids = get_count("Procedure", fhir_id)
    return str(total), [f"Procedure/{rid}" for rid in ids[:10]]


def _obs_component_template(
    fhir_id: str, panel_loinc: str, component_loinc: str
) -> tuple[str, list[str]]:
    """
    Extract a value from a specific component of the most recent panel observation.
    Falls back to searching the component code as a standalone observation (Synthea
    sometimes stores BP components as top-level Observations rather than inside a panel).
    Returns (NOT_FOUND, []) if neither search yields the value.
    """
    # Primary: panel search (e.g. LOINC 55284-4 BP panel with 8480-6 systolic component)
    bundle = fhir_get("Observation", {
        "patient": fhir_id,
        "code": panel_loinc,
        "_sort": "-date",
        "_count": 1,
    })
    entries = bundle.get("entry", [])
    if entries:
        resource = entries[0].get("resource", {})
        rid = resource.get("id")
        for comp in resource.get("component", []):
            codings = comp.get("code", {}).get("coding", [])
            if any(c.get("code") == component_loinc for c in codings):
                val = comp.get("valueQuantity", {}).get("value")
                if val is not None:
                    return str(round(float(val), 1)), ([f"Observation/{rid}"] if rid else [])

    # Fallback: component stored as a standalone observation
    bundle2 = fhir_get("Observation", {
        "patient": fhir_id,
        "code": component_loinc,
        "_sort": "-date",
        "_count": 1,
    })
    entries2 = bundle2.get("entry", [])
    if entries2:
        resource = entries2[0].get("resource", {})
        rid = resource.get("id")
        val = resource.get("valueQuantity", {}).get("value")
        if val is not None:
            return str(round(float(val), 1)), ([f"Observation/{rid}"] if rid else [])

    return NOT_FOUND, []


def _weight_trend_template(fhir_id: str) -> tuple[str, list[str]] | None:
    """
    Compare oldest vs. newest body weight.
    Returns ('increased'|'decreased'|'unchanged', [oldest_id, newest_id]).
    Returns None (skip) when the patient has fewer than 2 distinct weight observations —
    the question is ill-posed for a patient with only one measurement.
    """
    oldest_bundle = fhir_get("Observation", {
        "patient": fhir_id, "code": "29463-7", "_sort": "date", "_count": 1,
    })
    newest_bundle = fhir_get("Observation", {
        "patient": fhir_id, "code": "29463-7", "_sort": "-date", "_count": 1,
    })
    old_entries = oldest_bundle.get("entry", [])
    new_entries = newest_bundle.get("entry", [])
    if not old_entries or not new_entries:
        return None

    old_r = old_entries[0]["resource"]
    new_r = new_entries[0]["resource"]
    old_id, new_id = old_r.get("id"), new_r.get("id")

    if old_id == new_id:  # Only one observation — trend question is meaningless
        return None

    old_val = old_r.get("valueQuantity", {}).get("value")
    new_val = new_r.get("valueQuantity", {}).get("value")
    if old_val is None or new_val is None:
        return None

    old_val, new_val = float(old_val), float(new_val)
    direction = "increased" if new_val > old_val else ("decreased" if new_val < old_val else "unchanged")
    ids = list({f"Observation/{old_id}", f"Observation/{new_id}"})
    return direction, ids


def _obs_count_template(fhir_id: str, loinc: str) -> tuple[str, list[str]]:
    """
    Count all observations of a specific type.
    Returns "0" when none exist — tests that the model reads bundle total correctly
    rather than assuming there is always at least one result.
    """
    total, ids = get_count("Observation", fhir_id, {"code": loinc})
    return str(total), [f"Observation/{rid}" for rid in ids[:10]]


# ---------------------------------------------------------------------------
# Question templates
# ---------------------------------------------------------------------------

QUESTION_TEMPLATES = [
    # --- Simple demographic lookups (easy: single Patient resource field) ---
    {
        "id_prefix": "demo",
        "template": "What is the birth date of patient {fhir_id}?",
        "derive": lambda p, fhir_id: (p.get("birthDate"), [f"Patient/{fhir_id}"]),
    },
    {
        "id_prefix": "dgender",
        "template": "What is the gender of patient {fhir_id}?",
        "derive": lambda p, fhir_id: (p.get("gender"), [f"Patient/{fhir_id}"]),
    },
    # --- Filtered counts (medium difficulty: require the right status/date filter) ---
    {
        "id_prefix": "dact_cond",
        "template": "How many active conditions does patient {fhir_id} currently have?",
        "derive": lambda p, fhir_id: _filtered_count_template(
            "Condition", fhir_id, {"clinical-status": "active"}
        ),
    },
    {
        "id_prefix": "dproc_count",
        "template": "How many procedures has patient {fhir_id} had in total?",
        "derive": lambda p, fhir_id: _proc_count_template(fhir_id),
    },
    {
        "id_prefix": "dact_med",
        "template": "How many active medication requests does patient {fhir_id} currently have?",
        "derive": lambda p, fhir_id: _filtered_count_template(
            "MedicationRequest", fhir_id, {"status": "active"}
        ),
    },
    # --- Most-recent single observation (easy-medium: requires correct LOINC + FHIR access) ---
    {
        "id_prefix": "dwt",
        "template": "What was the most recent body weight (kg) recorded for patient {fhir_id}?",
        "derive": lambda p, fhir_id: _obs_template(fhir_id, "29463-7"),
    },
    {
        "id_prefix": "dbmi",
        "template": "What was the most recent BMI recorded for patient {fhir_id}?",
        "derive": lambda p, fhir_id: _obs_template(fhir_id, "39156-5"),
    },
    {
        "id_prefix": "dhr",
        "template": "What was the most recent heart rate (beats/min) recorded for patient {fhir_id}?",
        "derive": lambda p, fhir_id: _obs_template(fhir_id, "8867-4"),
    },
    # --- Component extraction (medium-hard: BP is a panel; systolic lives in a component) ---
    {
        "id_prefix": "dsbp",
        "template": "What was the most recent systolic blood pressure (mmHg) for patient {fhir_id}?",
        "derive": lambda p, fhir_id: _obs_component_template(fhir_id, "55284-4", "8480-6"),
    },
    # --- Rare lab (hard: only diabetic/at-risk patients have HbA1c records) ---
    {
        "id_prefix": "dhba1c",
        "template": "What was the most recent hemoglobin A1c (%) recorded for patient {fhir_id}?",
        "derive": lambda p, fhir_id: _obs_template(fhir_id, "4548-4"),
    },
    # --- Multi-query trend (hard: requires two queries with opposite sort orders + comparison) ---
    {
        "id_prefix": "dwt_trend",
        "template": (
            "Has patient {fhir_id}'s body weight increased or decreased "
            "from their first to their most recent recorded measurement? "
            "Answer with one word: increased, decreased, or unchanged."
        ),
        "derive": lambda p, fhir_id: _weight_trend_template(fhir_id),
    },
    # --- Observation count (hard: model must read bundle total, not just fetch the latest value) ---
    {
        "id_prefix": "dwt_count",
        "template": "How many body weight observations have been recorded for patient {fhir_id}?",
        "derive": lambda p, fhir_id: _obs_count_template(fhir_id, "29463-7"),
    },
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patients-file", default=PATIENT_IDS_PATH)
    parser.add_argument("--output", default=OUTPUT_PATH)
    parser.add_argument("--max-questions", type=int, default=300)
    args = parser.parse_args()

    if not os.path.exists(args.patients_file):
        print(f"ERROR: {args.patients_file} not found. Run import_synthea.py first.")
        sys.exit(1)

    with open(args.patients_file) as f:
        patient_ids = json.load(f)

    if not patient_ids:
        print("ERROR: No patient IDs found.")
        sys.exit(1)

    print(f"Loaded {len(patient_ids)} patient IDs.")

    eval_questions = []
    q_idx = 0

    for fhir_id in patient_ids:
        if len(eval_questions) >= args.max_questions:
            break

        patient = get_patient_resource(fhir_id)
        if not patient or "id" not in patient:
            print(f"  WARN: Could not fetch Patient/{fhir_id}, skipping.")
            continue

        patient_q_count = 0
        for tmpl in QUESTION_TEMPLATES:
            if len(eval_questions) >= args.max_questions:
                break

            try:
                result = tmpl["derive"](patient, fhir_id)
            except Exception as e:
                print(f"  WARN: template {tmpl['id_prefix']} failed for {fhir_id}: {e}")
                continue

            if result is None:
                # derive() returns None only when the question is ill-posed for this
                # patient (e.g. weight trend with only one measurement, or no valid
                # year for the encounter-count question). Skip silently.
                continue

            # Unpack: derive may return (answer, ids) or (question_text, answer, ids)
            if len(result) == 3:
                question_text, answer, resource_ids = result
            else:
                answer, resource_ids = result
                if tmpl["template"] is None:
                    continue
                question_text = tmpl["template"].format(fhir_id=fhir_id)

            # answer=None means the Patient resource itself is missing a required field
            # (e.g. no birthDate). Skip rather than storing None as ground truth.
            if answer is None:
                continue

            eval_questions.append({
                "id": f"{tmpl['id_prefix']}_{q_idx:04d}",
                "question": question_text,
                "ground_truth_answer": answer,
                "ground_truth_resource_ids": resource_ids,
                "patient_subject_id": fhir_id,
            })
            q_idx += 1
            patient_q_count += 1

        print(f"  Patient {fhir_id}: {patient_q_count} questions")

    print(f"\nGenerated {len(eval_questions)} questions total.")

    template_counts = {}
    for q in eval_questions:
        prefix = q["id"].rsplit("_", 1)[0]
        template_counts[prefix] = template_counts.get(prefix, 0) + 1
    for prefix, count in sorted(template_counts.items()):
        print(f"  {prefix}: {count}")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(eval_questions, f, indent=2)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
