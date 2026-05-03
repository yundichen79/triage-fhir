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
import urllib.parse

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


def _encode_fhir_token_param_value(s: str) -> str:
    """
    Synthea uses conditional URLs like:
      Practitioner?identifier=http://hl7.org/fhir/sid/us-npi|123
    The unencoded ':' and '/' in the token make HAPI reject the match URL (HAPI-1091).
    Percent-encode the identifier value; HAPI decodes it for the search.
    """
    if "identifier=" not in s:
        return s
    if "?" in s:
        path, q = s.split("?", 1)
        parts = q.split("&")
        fixed = []
        for p in parts:
            if p.startswith("identifier="):
                val = p[len("identifier=") :]
                fixed.append("identifier=" + urllib.parse.quote(val, safe=""))
            else:
                fixed.append(p)
        return path + "?" + "&".join(fixed)
    if s.startswith("identifier="):
        val = s[len("identifier=") :]
        return "identifier=" + urllib.parse.quote(val, safe="")
    return s


def _patch_synthea_bundle_for_hapi(obj) -> None:
    """In-place: fix conditional reference / ifNoneExist strings for HAPI match URL parsing."""
    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            if k in ("reference", "ifNoneExist") and isinstance(v, str) and "identifier=" in v:
                obj[k] = _encode_fhir_token_param_value(v)
            else:
                _patch_synthea_bundle_for_hapi(v)
    elif isinstance(obj, list):
        for el in obj:
            _patch_synthea_bundle_for_hapi(el)


def post_bundle(filepath: str, read_timeout: float = 300.0) -> bool:
    """POST a Synthea FHIR transaction bundle to HAPI FHIR. Returns True on success.

    A transaction bundle is processed as one request: HAPI often does not return until
    the full transaction and indexing are done, so a read of several minutes is normal
    for large Synthea bundles, especially after many prior imports. Increase
    --http-read-timeout if you still see ReadTimeout.
    Do not blindly re-post the same file after a client timeout: the server may have
    already committed the transaction.
    """
    with open(filepath) as f:
        bundle = json.load(f)

    _patch_synthea_bundle_for_hapi(bundle)

    # (connect, read) — HAPI may send the HTTP response only when the full tx completes
    timeouts = (30.0, float(read_timeout))
    name = os.path.basename(filepath)
    try:
        r = requests.post(
            FHIR_BASE,
            json=bundle,
            headers={"Content-Type": "application/fhir+json"},
            timeout=timeouts,
        )
    except requests.exceptions.ReadTimeout:
        print(
            f"  ERROR: no HTTP response before read timeout ({read_timeout:.0f}s). "
            f"The bundle may still be loading on the server; check {FHIR_BASE}/_history or re-run "
            f"this file with a higher --http-read-timeout before assuming failure."
        )
        return False
    except requests.exceptions.RequestException as e:
        print(f"  ERROR: {e!s}")
        return False

    if r.status_code in (200, 201):
        return True
    print(f"  WARN: HTTP {r.status_code} for {name}: {r.text[:400]}")
    return False


def main():
    parser = argparse.ArgumentParser(description="Import Synthea FHIR bundles into HAPI FHIR")
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR,
        help="Directory containing Synthea FHIR JSON files (default: data/raw/synthea-fhir/)",
    )
    parser.add_argument(
        "--http-read-timeout",
        type=float,
        default=300.0,
        metavar="SEC",
        help="Max seconds to wait for HAPI to return after a single bundle POST (default: 300). "
             "Large Synthea bundles and a large DB can exceed 120s. Increase to e.g. 600 if needed.",
    )
    args = parser.parse_args()

    if not wait_for_server():
        sys.exit(1)

    data_dir = os.path.abspath(args.data_dir)
    if not os.path.isdir(data_dir):
        print(f"ERROR: Data directory not found: {data_dir}")
        sys.exit(1)

    all_files = sorted(f for f in os.listdir(data_dir) if f.endswith(".json"))
    if not all_files:
        print(f"ERROR: No JSON files found in {data_dir}")
        sys.exit(1)

    # hospitalInformation and practitionerInformation bundles contain shared
    # Practitioner / Organization / Location resources that every patient bundle
    # references via conditional URLs (e.g. Practitioner?identifier=...).
    # They MUST be imported before any patient bundle or HAPI returns 404.
    PRIORITY_PREFIXES = ("hospitalinformation", "practitionerinformation")
    priority_files = [f for f in all_files if f.lower().startswith(PRIORITY_PREFIXES)]
    patient_files  = [f for f in all_files if not f.lower().startswith(PRIORITY_PREFIXES)]
    json_files = priority_files + patient_files

    print(f"Found {len(json_files)} JSON files in {data_dir}")
    print(f"  HTTP read timeout per request: {args.http_read_timeout:.0f}s")
    if priority_files:
        print(f"  Importing shared-resource files first: {priority_files}")

    success = 0
    errors = 0

    for i, filename in enumerate(json_files, 1):
        filepath = os.path.join(data_dir, filename)
        print(f"  [{i}/{len(json_files)}] Importing {filename}...", end=" ", flush=True)
        if post_bundle(filepath, read_timeout=args.http_read_timeout):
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
