"""
Import Synthea-generated FHIR R4 Bundle JSON files into a local HAPI FHIR server.

Synthea outputs one Transaction Bundle JSON file per patient. HAPI FHIR accepts
these via a single POST to the base endpoint.

Usage:
    # 1. Start the HAPI FHIR server:
    #    docker compose up -d
    #
    # 2. Run this script:
    #    python fhir_server/import_synthea.py
    #    python fhir_server/import_synthea.py --data-dir /path/to/synthea/output/fhir
"""

import argparse
import json
import os
import sys
import time

import requests

FHIR_BASE = "http://localhost:8080/fhir"
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(__file__), "../data/raw/synthea-fhir")
PATIENT_IDS_PATH = os.path.join(os.path.dirname(__file__), "../data/processed/synthea_patient_ids.json")


def wait_for_server(max_wait=120):
    print("Waiting for HAPI FHIR server to be ready...")
    for i in range(max_wait):
        try:
            r = requests.get(f"{FHIR_BASE}/metadata", timeout=5)
            if r.status_code == 200:
                print("Server is ready.")
                return True
        except requests.exceptions.ConnectionError:
            pass
        time.sleep(1)
        if i % 10 == 0:
            print(f"  Still waiting... ({i}s)")
    print("ERROR: Server did not become ready in time.")
    return False


def post_bundle(filepath: str) -> bool:
    """POST a Synthea FHIR transaction bundle to HAPI FHIR. Returns True on success."""
    with open(filepath) as f:
        bundle = json.load(f)

    r = requests.post(
        FHIR_BASE,
        json=bundle,
        headers={"Content-Type": "application/fhir+json"},
        timeout=60,
    )

    if r.status_code not in (200, 201):
        print(f"  WARN: HTTP {r.status_code} for {os.path.basename(filepath)}: {r.text[:200]}")
        return []

    return r.status_code in (200, 201)


def main():
    parser = argparse.ArgumentParser(description="Import Synthea FHIR bundles into HAPI FHIR")
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR,
        help="Directory containing Synthea FHIR JSON files (default: data/raw/synthea-fhir/)",
    )
    args = parser.parse_args()

    if not wait_for_server():
        sys.exit(1)

    data_dir = os.path.abspath(args.data_dir)
    if not os.path.isdir(data_dir):
        print(f"ERROR: Data directory not found: {data_dir}")
        sys.exit(1)

    json_files = sorted(f for f in os.listdir(data_dir) if f.endswith(".json"))
    if not json_files:
        print(f"ERROR: No JSON files found in {data_dir}")
        sys.exit(1)

    print(f"Found {len(json_files)} JSON files in {data_dir}")

    success = 0
    errors = 0

    for i, filename in enumerate(json_files, 1):
        filepath = os.path.join(data_dir, filename)
        print(f"  [{i}/{len(json_files)}] Importing {filename}...", end=" ", flush=True)
        if post_bundle(filepath):
            print("OK")
            success += 1
        else:
            print("FAILED")
            errors += 1

    print(f"\nImported {success}/{len(json_files)} bundles ({errors} errors).")

    # Collect patient IDs by querying HAPI FHIR directly — more reliable than parsing
    # transaction response locations, which HAPI may return as full URLs.
    print("Collecting Patient FHIR IDs from server...")
    all_patient_ids = []
    url = f"{FHIR_BASE}/Patient"
    while url:
        r = requests.get(url, params={"_count": 200, "_elements": "id"} if "?" not in url else {},
                         headers={"Accept": "application/fhir+json"}, timeout=30)
        if not r.ok:
            print(f"WARN: Could not query patients: {r.status_code}")
            break
        bundle = r.json()
        for entry in bundle.get("entry", []):
            pid = entry.get("resource", {}).get("id")
            if pid:
                all_patient_ids.append(pid)
        # Follow next page if present
        url = next((l["url"] for l in bundle.get("link", []) if l.get("relation") == "next"), None)

    print(f"Collected {len(all_patient_ids)} Patient FHIR IDs.")

    os.makedirs(os.path.dirname(PATIENT_IDS_PATH), exist_ok=True)
    with open(PATIENT_IDS_PATH, "w") as f:
        json.dump(all_patient_ids, f, indent=2)
    print(f"Saved patient IDs to {PATIENT_IDS_PATH}")

    print("\nDone. Run verify_synthea_import.py to check resource counts.")


if __name__ == "__main__":
    main()
