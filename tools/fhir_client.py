"""
Thin wrapper around the HAPI FHIR REST API.
All agent tool calls ultimately flow through this module.
"""

import re
import requests
from tenacity import retry, stop_after_attempt, wait_exponential
from config import FHIR_BASE_URL, FHIR_DEFAULT_COUNT

_UUID_RE = re.compile(
    r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', re.IGNORECASE
)


class FHIRClient:
    def __init__(self, base_url: str = FHIR_BASE_URL):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/fhir+json"})

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    def search(self, resource_type: str, params: dict = None, count: int = FHIR_DEFAULT_COUNT) -> dict:
        """
        Search for FHIR resources of a given type.
        Returns a Bundle dict with 'total' and 'entry' keys, or an error dict.
        """
        query = {"_count": count}
        if params:
            query.update(params)

        try:
            r = self.session.get(f"{self.base_url}/{resource_type}", params=query, timeout=30)
        except requests.exceptions.RequestException as e:
            return {"error": str(e), "entry": [], "total": 0}

        if r.status_code == 404:
            return {"entry": [], "total": 0}
        if r.status_code == 400:
            return {"error": f"Bad request: {r.text[:300]}", "entry": [], "total": 0}
        if not r.ok:
            return {"error": f"HTTP {r.status_code}: {r.text[:300]}", "entry": [], "total": 0}

        bundle = r.json()
        # Flatten entry list to just the resource objects + their full IDs
        resources = []
        for entry in bundle.get("entry", []):
            resource = entry.get("resource", {})
            resource["_full_url"] = entry.get("fullUrl", "")
            resources.append(resource)

        return {
            "total": bundle.get("total", len(resources)),
            "entry": resources,
        }

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    def get(self, resource_type: str, resource_id: str) -> dict:
        """
        Retrieve a single FHIR resource by ID.
        Returns the resource dict, or an error dict.
        """
        try:
            r = self.session.get(f"{self.base_url}/{resource_type}/{resource_id}", timeout=30)
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}

        if r.status_code == 404:
            return {"error": f"{resource_type}/{resource_id} not found"}
        if not r.ok:
            return {"error": f"HTTP {r.status_code}: {r.text[:300]}"}

        return r.json()

    def get_patient_fhir_id(self, subject_id: str) -> str | None:
        """
        Resolve a patient identifier to a FHIR Patient UUID.

        Synthea patients: pass the HAPI-assigned UUID directly — it is returned as-is.
        MIMIC patients: looks up by subject_id integer via identifier search.
        """
        if _UUID_RE.match(subject_id) or subject_id.isdigit():
            return subject_id

        bundle = self.search("Patient", {"identifier": subject_id})
        entries = bundle.get("entry", [])
        if not entries:
            # Try with the full identifier system URL
            bundle = self.search("Patient", {"identifier": f"http://mimic.mit.edu/fhir/mimic/identifier/patient|{subject_id}"})
            entries = bundle.get("entry", [])
        if entries:
            return entries[0].get("id")
        return None


# Module-level singleton
_client = None


def get_client() -> FHIRClient:
    global _client
    if _client is None:
        _client = FHIRClient()
    return _client
