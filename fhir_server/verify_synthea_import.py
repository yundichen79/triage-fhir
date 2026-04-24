"""
Verify that Synthea FHIR data was imported correctly into HAPI FHIR.

Usage:
    python fhir_server/verify_synthea_import.py
"""

import requests

FHIR_BASE = "http://localhost:8080/fhir"

# Minimum expected counts for a 100-patient Synthea dataset
EXPECTED_MIN_COUNTS = {
    "Patient": 50,
    "Encounter": 100,
    "Observation": 500,
    "Condition": 100,
    "Procedure": 50,
    "MedicationRequest": 50,
}


def get_count(resource_type):
    r = requests.get(
        f"{FHIR_BASE}/{resource_type}",
        params={"_summary": "count"},
        headers={"Accept": "application/fhir+json"},
        timeout=30,
    )
    if r.status_code == 200:
        return r.json().get("total", 0)
    return None


def sample_patient():
    """Print a sample Patient FHIR ID for smoke-testing the pipeline."""
    r = requests.get(
        f"{FHIR_BASE}/Patient",
        params={"_count": 3},
        headers={"Accept": "application/fhir+json"},
        timeout=10,
    )
    if r.status_code == 200:
        bundle = r.json()
        entries = bundle.get("entry", [])
        if entries:
            print("\nSample Patient FHIR IDs (use these as subject_id in the pipeline):")
            for entry in entries:
                patient = entry.get("resource", {})
                fhir_id = patient.get("id")
                name_list = patient.get("name", [{}])
                name = name_list[0] if name_list else {}
                given = " ".join(name.get("given", []))
                family = name.get("family", "")
                print(f"  {fhir_id}  ({given} {family})")


def main():
    print("=" * 50)
    print("HAPI FHIR Synthea Import Verification")
    print("=" * 50)

    all_ok = True
    total = 0

    for resource_type, expected_min in EXPECTED_MIN_COUNTS.items():
        count = get_count(resource_type)
        if count is None:
            print(f"  {resource_type:30s}  ERROR (could not retrieve)")
            all_ok = False
        elif count < expected_min:
            print(f"  {resource_type:30s}  {count:6d}  (expected >= {expected_min}) *** LOW ***")
            all_ok = False
        else:
            print(f"  {resource_type:30s}  {count:6d}  OK")
        total += count or 0

    print(f"\n  Total resources checked: {total}")

    sample_patient()

    print("\n" + ("PASS: All resource counts look good." if all_ok else "WARN: Some counts are low — check the import."))


if __name__ == "__main__":
    main()
