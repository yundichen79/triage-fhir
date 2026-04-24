"""
Verify that the MIMIC-IV FHIR Demo data was imported correctly into HAPI FHIR.

Usage:
    python verify_import.py
"""

import requests

FHIR_BASE = "http://localhost:8080/fhir"

# Expected approximate resource counts from MIMIC-IV FHIR Demo v2.0 (100 patients)
EXPECTED_COUNTS = {
    "Patient": 100,
    "Encounter": 2000,
    "Observation": 20000,
    "Condition": 1000,
    "Procedure": 1000,
    "MedicationRequest": 1000,
    "MedicationAdministration": 5000,
    "Organization": 1,
    "Location": 10,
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
    """Retrieve a sample Patient and print its ID for cross-referencing with the benchmark CSV."""
    r = requests.get(
        f"{FHIR_BASE}/Patient",
        params={"_count": 1},
        headers={"Accept": "application/fhir+json"},
        timeout=10,
    )
    if r.status_code == 200:
        bundle = r.json()
        entries = bundle.get("entry", [])
        if entries:
            patient = entries[0]["resource"]
            fhir_id = patient.get("id")
            identifiers = patient.get("identifier", [])
            subject_id = next(
                (i.get("value") for i in identifiers if "subject" in i.get("system", "").lower()),
                None,
            )
            print(f"\nSample Patient: FHIR ID = {fhir_id}, subject_id = {subject_id}")


def main():
    print("=" * 50)
    print("HAPI FHIR Import Verification")
    print("=" * 50)

    all_ok = True
    total = 0

    for resource_type, expected_min in EXPECTED_COUNTS.items():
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

    print(f"\n  Total resources: {total}")

    sample_patient()

    print("\n" + ("PASS: All resource counts look good." if all_ok else "WARN: Some counts are low — check the import."))


if __name__ == "__main__":
    main()
