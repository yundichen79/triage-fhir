"""
Convert the FHIR-AgentBench questions_answers_sql_fhir.csv into eval_questions.json.

The CSV contains questions grounded in MIMIC-IV-FHIR.
We filter to only questions whose patient is in the 100-patient demo dataset.

For Synthea data, use --source synthea to generate eval questions directly from
the Synthea patients imported into HAPI FHIR (via generate_synthea_eval.py).

Usage:
    # MIMIC path — discover patients then prepare eval set:
    python evaluation/prepare_eval_data.py --discover-patients
    python evaluation/prepare_eval_data.py

    # Synthea path — generate eval questions from Synthea FHIR data:
    python evaluation/prepare_eval_data.py --source synthea
"""

import argparse
import json
import os
import re
import sys

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CSV_PATH = os.path.join(os.path.dirname(__file__), "../data/benchmark/questions_answers_sql_fhir.csv")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "../data/processed/eval_questions.json")
DEMO_PATIENTS_PATH = os.path.join(os.path.dirname(__file__), "../data/processed/demo_patient_ids.json")
SYNTHEA_PATIENTS_PATH = os.path.join(os.path.dirname(__file__), "../data/processed/synthea_patient_ids.json")
SYNTHEA_EVAL_PATH = os.path.join(os.path.dirname(__file__), "../data/processed/eval_questions_synthea.json")
FHIR_BASE = "http://localhost:8080/fhir"


def discover_demo_patients() -> list:
    """Query HAPI FHIR to get all demo patient subject_ids."""
    print("Discovering patient subject_ids from HAPI FHIR...")
    r = requests.get(
        f"{FHIR_BASE}/Patient",
        params={"_count": 200, "_elements": "id,identifier"},
        headers={"Accept": "application/fhir+json"},
        timeout=30,
    )
    if not r.ok:
        print(f"ERROR: {r.status_code} {r.text[:200]}")
        return []

    bundle = r.json()
    subject_ids = []
    for entry in bundle.get("entry", []):
        patient = entry.get("resource", {})
        for ident in patient.get("identifier", []):
            val = ident.get("value", "")
            if val.isdigit():
                subject_ids.append(val)
                break

    print(f"Found {len(subject_ids)} patients.")
    return subject_ids


def extract_subject_id_from_question(question: str) -> str | None:
    """Try to extract a MIMIC subject_id from the question text."""
    # FHIR-AgentBench questions typically include the patient identifier
    match = re.search(r'\b(1\d{4,6})\b', question)
    if match:
        return match.group(1)
    return None


def parse_fhir_resource_ids(fhir_col: str) -> list:
    """
    Parse the fhir_resources column from the benchmark CSV.
    Format varies — may be a JSON list, comma-separated string, or empty.
    """
    if not isinstance(fhir_col, str) or not fhir_col.strip():
        return []

    # Try JSON parsing first
    try:
        parsed = json.loads(fhir_col)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except (json.JSONDecodeError, ValueError):
        pass

    # Fallback: comma-separated
    return [x.strip() for x in fhir_col.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--discover-patients", action="store_true",
                        help="Query HAPI FHIR to discover demo patient IDs and save them")
    parser.add_argument("--source", choices=["mimic", "synthea"], default="mimic",
                        help="Data source: 'mimic' (default) uses the FHIR-AgentBench CSV; "
                             "'synthea' delegates to generate_synthea_eval.py")
    parser.add_argument("--csv", default=CSV_PATH)
    parser.add_argument("--output", default=OUTPUT_PATH)
    parser.add_argument("--max-questions", type=int, default=300,
                        help="Maximum number of questions to include")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    # Synthea path: delegate to generate_synthea_eval.py
    if args.source == "synthea":
        import subprocess
        generate_script = os.path.join(os.path.dirname(__file__), "generate_synthea_eval.py")
        print("Running generate_synthea_eval.py for Synthea data...")
        result = subprocess.run(
            [sys.executable, generate_script,
             "--max-questions", str(args.max_questions),
             "--output", SYNTHEA_EVAL_PATH],
            check=False,
        )
        if result.returncode != 0:
            print("ERROR: generate_synthea_eval.py failed.")
            sys.exit(1)
        print(f"Synthea eval questions saved to {SYNTHEA_EVAL_PATH}")
        return

    if args.discover_patients:
        subject_ids = discover_demo_patients()
        with open(DEMO_PATIENTS_PATH, "w") as f:
            json.dump(subject_ids, f, indent=2)
        print(f"Saved demo patient IDs to {DEMO_PATIENTS_PATH}")
        return

    # Load demo patient IDs
    if os.path.exists(DEMO_PATIENTS_PATH):
        with open(DEMO_PATIENTS_PATH) as f:
            demo_patients = set(json.load(f))
        print(f"Loaded {len(demo_patients)} demo patient subject_ids.")
    else:
        print("WARNING: demo_patient_ids.json not found. Run --discover-patients first.")
        print("Proceeding without patient filtering (all questions included).")
        demo_patients = None

    # Load the benchmark CSV
    print(f"Loading benchmark CSV from {args.csv}...")
    df = pd.read_csv(args.csv)
    print(f"Total questions in CSV: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    # Normalize column names (the CSV may use different casing)
    df.columns = [c.lower().strip() for c in df.columns]

    # Expected columns: question, answer, fhir_resources (may vary)
    question_col = next((c for c in df.columns if "question" in c), None)
    answer_col = next((c for c in df.columns if "answer" in c), None)
    fhir_col = next((c for c in df.columns if "fhir" in c), None)

    if not question_col or not answer_col:
        print(f"ERROR: Could not find question/answer columns. Columns: {list(df.columns)}")
        sys.exit(1)

    eval_questions = []

    for idx, row in df.iterrows():
        question = str(row[question_col]).strip()
        answer = str(row[answer_col]).strip()
        fhir_ids = parse_fhir_resource_ids(str(row[fhir_col]) if fhir_col else "")

        # Try to extract subject_id from the question
        subject_id = extract_subject_id_from_question(question)

        # Filter to demo patients if we have the list
        if demo_patients is not None and subject_id and subject_id not in demo_patients:
            continue

        eval_questions.append({
            "id": f"q{idx:04d}",
            "question": question,
            "ground_truth_answer": answer,
            "ground_truth_resource_ids": fhir_ids,
            "patient_subject_id": subject_id or "",
        })

        if len(eval_questions) >= args.max_questions:
            break

    print(f"Filtered to {len(eval_questions)} questions.")

    with open(args.output, "w") as f:
        json.dump(eval_questions, f, indent=2)

    print(f"Saved eval questions to {args.output}")


if __name__ == "__main__":
    main()
