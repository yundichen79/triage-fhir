"""
Query Agent — Agent 1 of TRIAGE-FHIR.

Converts a natural language clinical question into a sequential FHIR API retrieval
plan and executes it, returning retrieved resources and their IDs.
"""

import json
import re
import os
from dataclasses import dataclass, field

from config import CLAUDE_MODEL, MAX_QUERY_ITERATIONS, make_anthropic_client
from tools.fhir_tools import FHIR_TOOL_DEFINITIONS, execute_tool_calls
from tools.fhir_client import get_client
from tools.fhir_resource_index import get_resource_table_text

# Cap server round-trips when backfilling full JSON for listed IDs.
_MAX_BACKFILL = 32

# Load system prompt template
_PROMPT_PATH = os.path.join(os.path.dirname(__file__), "../prompts/query_agent_system.txt")
with open(_PROMPT_PATH) as f:
    _SYSTEM_TEMPLATE = f.read()

_FHIR_TABLE = get_resource_table_text()
SYSTEM_PROMPT = _SYSTEM_TEMPLATE.replace("{FHIR_RESOURCE_TABLE}", _FHIR_TABLE)

client = make_anthropic_client()


@dataclass
class QueryAgentResult:
    plan_steps: list = field(default_factory=list)
    retrieved_resources: list = field(default_factory=list)
    retrieved_resource_ids: list = field(default_factory=list)
    retrieved_resources_summary: str = ""
    api_calls_made: list = field(default_factory=list)
    iteration_count: int = 0
    raw_output: str = ""
    error: str = ""


def _build_user_prompt(question: str, patient_context: dict, feedback: str = None) -> str:
    subject_id = patient_context.get("subject_id", "unknown")
    prompt = f"Clinical Question: {question}\n\nPatient subject_id: {subject_id}"
    fhir_id = patient_context.get("fhir_id")
    if fhir_id:
        prompt += (
            f"\nPatient FHIR UUID (pre-resolved): {fhir_id}"
            " — use this ID directly in your search calls; skip get_patient_fhir_id."
        )
    if feedback:
        prompt += f"\n\n## Refinement Feedback from Verification Agent\n{feedback}\n\nPlease revise your retrieval plan to address these issues."
    return prompt


def _parse_output(raw_text: str) -> dict:
    """Extract the structured JSON from a ```json ... ``` block.

    Uses JSONDecoder.raw_decode on the first `{` so nested objects in plan_steps
    and retrieved_resources are not truncated (regex ``{.*?}`` breaks on inner `}`).
    """
    start = re.search(r"```json\s*", raw_text, re.IGNORECASE)
    if start:
        inner = raw_text[start.end() :]
        if "```" in inner:
            inner = inner.split("```", 1)[0]
        s = inner.lstrip()
        if s.startswith("{"):
            try:
                obj, _ = json.JSONDecoder().raw_decode(s)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass

    # Last resort: first bare JSON object (only works for shallow objects)
    match = re.search(r"(\{[^{}]*\"retrieved_resource_ids\"[^{}]*\})", raw_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    return {}


def _resource_key(res: dict) -> tuple | None:
    rtype, rid = res.get("resourceType"), res.get("id")
    if rtype and rid is not None:
        return (str(rtype), str(rid))
    return None


def _backfill_retrieved_resources(
    resource_ids: list, resources: list | None
) -> list:
    """Ensure the Reasoning Agent gets full resource JSON, not just IDs from the final summary.

    The model often lists `retrieved_resource_ids` but omits or mangles
    `retrieved_resources` in the final ```json` block. Without bodies, the Reasoning
    Agent has no `birthDate`, `gender`, vital values, etc.
    """
    out: list = [r for r in (resources or []) if isinstance(r, dict)]
    have: set = set()
    for r in out:
        if k := _resource_key(r):
            have.add(k)

    client = get_client()
    n_fetch = 0
    for ref in resource_ids or []:
        if n_fetch >= _MAX_BACKFILL:
            break
        if not isinstance(ref, str) or ref.count("/") < 1:
            continue
        rtype, rid = ref.split("/", 1)
        rtype, rid = rtype.strip(), rid.strip()
        key = (rtype, rid)
        if not rtype or not rid or key in have:
            continue
        res = client.get(rtype, rid)
        if (
            isinstance(res, dict)
            and res.get("resourceType")
            and "error" not in res
        ):
            out.append(res)
            have.add(key)
            n_fetch += 1
    return out


def _extract_text(content_blocks) -> str:
    """Extract plain text from Claude response content blocks."""
    parts = []
    for block in content_blocks:
        if hasattr(block, "type") and block.type == "text":
            parts.append(block.text)
    return "\n".join(parts)


def run_query_agent(
    question: str,
    patient_context: dict,
    feedback: str = None,
    multi_turn: bool = True,
) -> QueryAgentResult:
    """
    Run the Query Agent on a clinical question.

    Args:
        question: Natural language clinical question.
        patient_context: Dict with at minimum {'subject_id': '10006'}.
        feedback: Optional refinement feedback from the Verification Agent.
        multi_turn: If False, agent generates a plan but executes it in a single batch
                    (used for single-turn ablation study).

    Returns:
        QueryAgentResult with retrieved resources and IDs.
    """
    result = QueryAgentResult()
    messages = [{"role": "user", "content": _build_user_prompt(question, patient_context, feedback)}]

    for iteration in range(MAX_QUERY_ITERATIONS):
        result.iteration_count = iteration + 1

        response = client.messages.create(
            model=CLAUDE_MODEL,
            system=SYSTEM_PROMPT,
            tools=FHIR_TOOL_DEFINITIONS,
            messages=messages,
            max_tokens=4096,
        )

        if response.stop_reason == "tool_use":
            tool_results = execute_tool_calls(response.content)
            result.api_calls_made.extend(
                [b.name for b in response.content if hasattr(b, "type") and b.type == "tool_use"]
            )
            messages.append({"role": "assistant", "content": response.content})

            if not multi_turn:
                # Single-turn mode: append tool results AND the force-JSON instruction as
                # a single user message (combining them avoids two consecutive user turns,
                # which the Claude API does not allow).
                force_json_instruction = {
                    "type": "text",
                    "text": (
                        "You have completed your retrieval. "
                        "Now produce your final structured JSON output exactly as specified "
                        "in the system prompt (the ```json block with plan_steps, "
                        "retrieved_resource_ids, retrieved_resources_summary, and "
                        "retrieved_resources). Do not call any more tools."
                    ),
                }
                messages.append({"role": "user", "content": tool_results + [force_json_instruction]})
                response = client.messages.create(
                    model=CLAUDE_MODEL,
                    system=SYSTEM_PROMPT,
                    messages=messages,
                    max_tokens=4096,
                )
                if response.stop_reason != "end_turn":
                    result.error = f"Unexpected stop_reason in single-turn mode: {response.stop_reason}"
                    break
            else:
                messages.append({"role": "user", "content": tool_results})

        if response.stop_reason == "end_turn":
            raw_text = _extract_text(response.content)
            result.raw_output = raw_text
            parsed = _parse_output(raw_text)

            result.plan_steps = parsed.get("plan_steps", [])
            result.retrieved_resource_ids = parsed.get("retrieved_resource_ids", [])
            result.retrieved_resources = parsed.get("retrieved_resources", [])
            result.retrieved_resources_summary = parsed.get("retrieved_resources_summary", "")
            result.retrieved_resources = _backfill_retrieved_resources(
                result.retrieved_resource_ids,
                result.retrieved_resources,
            )
            break

        if response.stop_reason not in ("tool_use", "end_turn"):
            result.error = f"Unexpected stop_reason: {response.stop_reason}"
            break

    # If the loop exhausted all iterations without ever reaching end_turn, the model kept
    # calling tools without producing its final JSON block. Set an explicit error so the
    # downstream agents can surface it rather than silently returning empty results.
    if (result.iteration_count >= MAX_QUERY_ITERATIONS
            and not result.retrieved_resource_ids
            and not result.retrieved_resources_summary
            and not result.error):
        result.error = (
            f"Query Agent exhausted {MAX_QUERY_ITERATIONS} iterations "
            "without producing structured output."
        )

    return result
