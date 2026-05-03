"""
Single-Agent Tool-Use Baseline.

One Claude agent with all 4 FHIR tools, prompted to both retrieve data AND produce
the final answer in a single multi-turn session. No separate verification or reasoning step.
"""

import json
import re
from dataclasses import dataclass, field

import anthropic

from config import CLAUDE_MODEL, MAX_QUERY_ITERATIONS, make_anthropic_client
from tools.fhir_tools import FHIR_TOOL_DEFINITIONS, execute_tool_calls
from tools.fhir_resource_index import get_resource_table_text

SYSTEM_PROMPT = f"""You are a clinical AI assistant with access to a FHIR R4 server.
Given a clinical question about a specific patient, you must:
1. Resolve the patient FHIR ID using get_patient_fhir_id.
2. Retrieve the necessary FHIR resources using the search tools.
3. Produce a final answer.

Your final response MUST end with exactly:
ANSWER: <your concise answer>

Answer format rules:
- Numbers: just the number (e.g., 180 not "180 mg/dL")
- Dates: YYYY-MM-DD format
- Counts: just the integer (use 0 if the search confirmed no matching records exist)
- Yes/no questions: yes or no (lowercase)
- Directional/trend questions: exactly one of: increased, decreased, unchanged
- Lists: comma-separated
- If the FHIR search confirms no records exist for an observation question: not found

{get_resource_table_text()}
"""

client = make_anthropic_client()


def _ids_from_tool_results(response_content, tool_results: list) -> list[str]:
    """Parse FHIR tool results and return ResourceType/id strings."""
    tool_use_map = {b.id: b for b in response_content if hasattr(b, "type") and b.type == "tool_use"}
    ids = []
    for result in tool_results:
        tool_block = tool_use_map.get(result["tool_use_id"])
        if not tool_block:
            continue
        try:
            data = json.loads(result["content"])
        except (json.JSONDecodeError, TypeError):
            continue

        name = tool_block.name
        if name == "search_fhir_resource":
            rt = tool_block.input.get("resource_type", "")
            for entry in data.get("entry", []):
                rid = entry.get("id") or entry.get("_id")
                actual_rt = entry.get("resourceType", rt)
                if rid:
                    ids.append(f"{actual_rt}/{rid}")
        elif name == "get_fhir_resource_by_id":
            rt = data.get("resourceType", tool_block.input.get("resource_type", ""))
            rid = data.get("id")
            if rt and rid:
                ids.append(f"{rt}/{rid}")
        elif name == "get_patient_fhir_id":
            pid = data.get("patient_fhir_id")
            if pid:
                ids.append(f"Patient/{pid}")
        elif name == "list_resource_references":
            for ref in data.get("references", []):
                if ref.get("id"):
                    ids.append(ref["id"])
    return ids


@dataclass
class SingleAgentResult:
    answer: str = ""
    retrieved_resource_ids: list = field(default_factory=list)
    total_llm_calls: int = 0
    refinement_rounds: int = 1
    raw_output: str = ""
    error: str = ""


def run(question: str, patient_context: dict) -> SingleAgentResult:
    result = SingleAgentResult()
    subject_id = patient_context.get("subject_id", "unknown")
    messages = [{"role": "user", "content": f"Clinical Question: {question}\n\nPatient subject_id: {subject_id}"}]

    collected_ids: set[str] = set()

    for iteration in range(MAX_QUERY_ITERATIONS):
        result.total_llm_calls += 1

        response = client.messages.create(
            model=CLAUDE_MODEL,
            system=SYSTEM_PROMPT,
            tools=FHIR_TOOL_DEFINITIONS,
            messages=messages,
            max_tokens=4096,
        )

        if response.stop_reason == "tool_use":
            tool_results = execute_tool_calls(response.content)
            collected_ids.update(_ids_from_tool_results(response.content, tool_results))
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

        elif response.stop_reason == "end_turn":
            raw_text = "".join(
                block.text for block in response.content
                if hasattr(block, "type") and block.type == "text"
            )
            result.raw_output = raw_text
            match = re.search(r"ANSWER:\s*(.+?)(?:\n|$)", raw_text)
            if match:
                result.answer = match.group(1).strip()
            result.retrieved_resource_ids = list(collected_ids)
            break

        else:
            result.error = f"Unexpected stop_reason: {response.stop_reason}"
            break

    return result
