"""
Bulk-import MIMIC-IV FHIR Demo NDJSON files into a local HAPI FHIR server.

Usage:
    # 1. Start the HAPI FHIR server:
    #    docker compose up -d
    #
    # 2. In a separate terminal, serve the NDJSON files locally:
    #    cd ../data/raw && python -m http.server 9000
    #
    # 3. Run this script:
    #    python import_data.py
"""

import requests
import json
import time
import sys

FHIR_BASE = "http://localhost:8080/fhir"
FILE_SERVER = "http://host.docker.internal:9000"

# FHIR resource types included in MIMIC-IV FHIR Demo v2.0
RESOURCE_FILES = [
    "Patient",
    "Organization",
    "Location",
    "Encounter",
    "Condition",
    "Procedure",
    "Observation",
    "MedicationRequest",
    "MedicationAdministration",
    "MedicationDispense",
    "Medication",
]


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


def build_import_parameters():
    """Build the FHIR $import Parameters resource."""
    input_entries = []
    for resource_type in RESOURCE_FILES:
        input_entries.append({
            "name": "input",
            "part": [
                {"name": "type", "valueCode": resource_type},
                {"name": "url", "valueUrl": f"{FILE_SERVER}/{resource_type}.ndjson"},
            ],
        })

    return {
        "resourceType": "Parameters",
        "parameter": [
            {"name": "inputFormat", "valueCode": "application/fhir+ndjson"},
            {"name": "inputSource", "valueUri": FILE_SERVER},
            {"name": "storageDetail", "part": [{"name": "type", "valueCode": "https"}]},
        ] + input_entries,
    }


def trigger_import():
    params = build_import_parameters()
    print("Triggering $import operation...")
    r = requests.post(
        f"{FHIR_BASE}/$import",
        json=params,
        headers={"Content-Type": "application/fhir+json", "Prefer": "respond-async"},
        timeout=30,
    )

    if r.status_code in (200, 202):
        print(f"Import triggered successfully (HTTP {r.status_code}).")
        # If async, poll the status URL from the Content-Location header
        poll_url = r.headers.get("Content-Location")
        if poll_url:
            poll_import_status(poll_url)
    else:
        print(f"ERROR: Import failed with HTTP {r.status_code}")
        print(r.text)
        sys.exit(1)


def poll_import_status(poll_url, max_wait=600):
    print(f"Polling import status at: {poll_url}")
    start = time.time()
    while True:
        elapsed = time.time() - start
        if elapsed > max_wait:
            print("ERROR: Import timed out after 10 minutes.")
            sys.exit(1)

        r = requests.get(poll_url, timeout=10)
        if r.status_code == 200:
            print("Import completed successfully.")
            break
        elif r.status_code == 202:
            print(f"  Still importing... ({int(elapsed)}s elapsed)")
            time.sleep(10)
        else:
            print(f"ERROR: Unexpected status {r.status_code}: {r.text}")
            sys.exit(1)


def alternative_upload():
    """
    Fallback: upload each NDJSON file line-by-line as individual FHIR resources.
    Use this if $import is not supported by your HAPI version.
    """
    import os
    raw_dir = os.path.join(os.path.dirname(__file__), "../data/raw/mimic-fhir")

    for resource_type in RESOURCE_FILES:
        ndjson_path = os.path.join(raw_dir, f"{resource_type}.ndjson")
        if not os.path.exists(ndjson_path):
            print(f"  Skipping {resource_type}.ndjson (file not found)")
            continue

        count = 0
        errors = 0
        print(f"Uploading {resource_type}...")
        with open(ndjson_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                resource = json.loads(line)
                r = requests.put(
                    f"{FHIR_BASE}/{resource_type}/{resource['id']}",
                    json=resource,
                    headers={"Content-Type": "application/fhir+json"},
                    timeout=30,
                )
                if r.status_code in (200, 201):
                    count += 1
                else:
                    errors += 1
                    if errors <= 3:
                        print(f"  WARN: {r.status_code} for {resource_type}/{resource.get('id')}")

        print(f"  Uploaded {count} resources, {errors} errors.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=["bulk", "individual"],
        default="individual",
        help="'bulk' uses $import (requires file server); 'individual' uploads line-by-line (slower but reliable)",
    )
    args = parser.parse_args()

    if not wait_for_server():
        sys.exit(1)

    if args.method == "bulk":
        trigger_import()
    else:
        alternative_upload()

    print("\nDone. Run verify_import.py to check resource counts.")
