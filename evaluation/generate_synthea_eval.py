"""
Auto-generate a benchmark Q&A dataset from Synthea patient data in HAPI FHIR.

Queries the FHIR server for each patient and derives factual questions with
programmatically-known ground-truth answers and resource IDs.

Usage:
    python evaluation/generate_synthea_eval.py
    python evaluation/generate_synthea_eval.py --max-questions 300 --patients-per-template 50
"""

import argparse
import json
import os
import sys

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FHIR_BASE = "http://localhost:8080/fhir"
PATIENT_IDS_PATH = os.path.join(os.path.dirname(__file__), "../data/processed/synthea_patient_ids.json")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "../data/processed/eval_questions_synthea.json")


def fhir_get(path: str, params: dict = None) -> dict:
    r = requests.get(
        f"{FHIR_BASE}/{path}",
        params=params or {},
        headers={"Accept": "application/fhir+json"},
        timeout=30,
    )
    if r.ok:
        return r.json()
    return {}


def get_patient_resource(fhir_id: str) -> dict:
    return fhir_get(f"Patient/{fhir_id}")


def get_count(resource_type: str, patient_id: str, extra_params: dict = None) -> tuple[int, list[str]]:
    """Returns (count, [resource_ids])."""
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
    """Returns (value_string, resource_id) for the most recent observation with given LOINC code."""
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
    return None, None


QUESTION_TEMPLATES = [
    {
        "id_prefix": "demo",
        "template": "What is the birth date of patient {fhir_id}?",
        "derive": lambda p, fhir_id: (
            p.get("birthDate"),
            [f"Patient/{fhir_id}"],
        ),
    },
    {
        "id_prefix": "dgender",
        "template": "What is the gender of patient {fhir_id}?",
        "derive": lambda p, fhir_id: (
            p.get("gender"),
            [f"Patient/{fhir_id}"],
        ),
    },
    {
        "id_prefix": "dcond",
        "template": "How many conditions does patient {fhir_id} have?",
        "derive": lambda p, fhir_id: _count_template("Condition", fhir_id),
    },
    {
        "id_prefix": "denc",
        "template": "How many encounters does patient {fhir_id} have?",
        "derive": lambda p, fhir_id: _count_template("Encounter", fhir_id),
    },
    {
        "id_prefix": "dmed",
        "template": "How many medication requests does patient {fhir_id} have?",
        "derive": lambda p, fhir_id: _count_template("MedicationRequest", fhir_id),
    },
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
        "template": "What was the most recent heart rate recorded for patient {fhir_id}?",
        "derive": lambda p, fhir_id: _obs_template(fhir_id, "8867-4"),
    },
]


def _count_template(resource_type: str, fhir_id: str) -> tuple[str | None, list[str]]:
    total, ids = get_count(resource_type, fhir_id)
    if total == 0:
        return None, []
    return str(total), [f"{resource_type}/{rid}" for rid in ids[:10]]


def _obs_template(fhir_id: str, loinc: str) -> tuple[str | None, list[str]]:
    value, resource_id = get_latest_observation(fhir_id, loinc)
    if value is None:
        return None, []
    return value, [f"Observation/{resource_id}"] if resource_id else []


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

        for tmpl in QUESTION_TEMPLATES:
            if len(eval_questions) >= args.max_questions:
                break

            try:
                answer, resource_ids = tmpl["derive"](patient, fhir_id)
            except Exception as e:
                print(f"  WARN: template {tmpl['id_prefix']} failed for {fhir_id}: {e}")
                continue

            if not answer:
                continue

            question = tmpl["template"].format(fhir_id=fhir_id)
            eval_questions.append({
                "id": f"{tmpl['id_prefix']}_{q_idx:04d}",
                "question": question,
                "ground_truth_answer": answer,
                "ground_truth_resource_ids": resource_ids,
                "patient_subject_id": fhir_id,
            })
            q_idx += 1

        print(f"  Patient {fhir_id}: generated {sum(1 for q in eval_questions if q['patient_subject_id'] == fhir_id)} questions")

    print(f"\nGenerated {len(eval_questions)} questions total.")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(eval_questions, f, indent=2)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
