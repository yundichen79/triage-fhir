"""
Claude tool-use JSON schemas for FHIR operations, plus execution logic.
"""

import json
from tools.fhir_client import get_client

# ─── Tool Definitions (Claude tool-use schema format) ────────────────────────

FHIR_TOOL_DEFINITIONS = [
    {
        "name": "search_fhir_resource",
        "description": (
            "Search for FHIR resources of a given type using standard FHIR search parameters. "
            "Returns a bundle with 'total' (int) and 'entry' (list of resource dicts). "
            "Use _sort=-date to get most recent first. Use _count to limit results."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "resource_type": {
                    "type": "string",
                    "description": "FHIR resource type, e.g. Patient, Observation, Condition, Encounter, MedicationRequest",
                },
                "params": {
                    "type": "object",
                    "description": "FHIR search parameters as key-value pairs, e.g. {'patient': 'abc-123', 'code': '2345-7', '_sort': '-date', '_count': '10'}",
                },
            },
            "required": ["resource_type"],
        },
    },
    {
        "name": "get_fhir_resource_by_id",
        "description": (
            "Retrieve a single FHIR resource by its exact resource type and ID. "
            "Use this to fetch the full detail of a resource when you already know its ID."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "resource_type": {
                    "type": "string",
                    "description": "FHIR resource type, e.g. Observation, Patient, Condition",
                },
                "resource_id": {
                    "type": "string",
                    "description": "The FHIR resource ID (UUID string)",
                },
            },
            "required": ["resource_type", "resource_id"],
        },
    },
    {
        "name": "get_patient_fhir_id",
        "description": (
            "Resolve a MIMIC subject_id (integer string) to a FHIR Patient UUID. "
            "ALWAYS call this first before any patient-scoped searches — you need the FHIR Patient ID "
            "to use as the 'patient' parameter in other searches."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "subject_id": {
                    "type": "string",
                    "description": "The MIMIC subject_id as a string, e.g. '10006'",
                },
            },
            "required": ["subject_id"],
        },
    },
    {
        "name": "list_resource_references",
        "description": (
            "Search a resource type for a patient and return a summary list of (id, display) pairs. "
            "Useful for discovering what resources exist before fetching full details. "
            "Returns a list of dicts with 'id', 'resource_type', and 'summary' keys."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "resource_type": {
                    "type": "string",
                    "description": "FHIR resource type to list, e.g. Encounter, Condition",
                },
                "patient_fhir_id": {
                    "type": "string",
                    "description": "The FHIR Patient UUID (get this first with get_patient_fhir_id)",
                },
                "extra_params": {
                    "type": "object",
                    "description": "Additional FHIR search params to narrow the search, e.g. {'status': 'finished'}",
                },
            },
            "required": ["resource_type", "patient_fhir_id"],
        },
    },
]


# ─── Tool Execution ───────────────────────────────────────────────────────────

def execute_tool(tool_name: str, tool_input: dict) -> str:
    """Execute a single tool call and return the result as a JSON string."""
    client = get_client()

    if tool_name == "search_fhir_resource":
        result = client.search(
            tool_input["resource_type"],
            params=tool_input.get("params", {}),
        )
        # Trim large bundles to avoid token overflow: cap at 20 resources for the model
        if len(result.get("entry", [])) > 20:
            result["entry"] = result["entry"][:20]
            result["_truncated"] = True
        return json.dumps(result, default=str)

    elif tool_name == "get_fhir_resource_by_id":
        result = client.get(tool_input["resource_type"], tool_input["resource_id"])
        return json.dumps(result, default=str)

    elif tool_name == "get_patient_fhir_id":
        fhir_id = client.get_patient_fhir_id(tool_input["subject_id"])
        if fhir_id:
            return json.dumps({"patient_fhir_id": fhir_id, "status": "found"})
        return json.dumps({"patient_fhir_id": None, "status": "not_found",
                           "message": f"No Patient found for subject_id={tool_input['subject_id']}"})

    elif tool_name == "list_resource_references":
        params = {"patient": tool_input["patient_fhir_id"], "_count": "50"}
        params.update(tool_input.get("extra_params", {}))
        bundle = client.search(tool_input["resource_type"], params=params)

        references = []
        for resource in bundle.get("entry", []):
            ref_id = resource.get("id", "")
            resource_type = resource.get("resourceType", tool_input["resource_type"])
            # Build a human-readable summary from common fields
            summary_parts = []
            if "code" in resource:
                coding = resource["code"].get("coding", [{}])[0]
                summary_parts.append(coding.get("display", coding.get("code", "")))
            if "effectiveDateTime" in resource:
                summary_parts.append(resource["effectiveDateTime"][:10])
            if "period" in resource:
                start = resource["period"].get("start", "")[:10]
                summary_parts.append(f"period: {start}")
            if "status" in resource:
                summary_parts.append(f"status: {resource['status']}")

            references.append({
                "id": f"{resource_type}/{ref_id}",
                "summary": " | ".join(summary_parts) or "(no summary)",
            })

        return json.dumps({"total": bundle.get("total", 0), "references": references})

    else:
        return json.dumps({"error": f"Unknown tool: {tool_name}"})


def execute_tool_calls(content_blocks: list) -> list:
    """
    Process a list of Claude response content blocks, executing any tool_use blocks.
    Returns a list of tool_result content blocks for the next user message.
    """
    results = []
    for block in content_blocks:
        if block.type == "tool_use":
            output = execute_tool(block.name, block.input)
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output,
            })
    return results
