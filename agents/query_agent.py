"""
Query Agent — Agent 1 of TRIAGE-FHIR.

Converts a natural language clinical question into a sequential FHIR API retrieval
plan and executes it, returning retrieved resources and their IDs.
"""

import json
import re
import os
from dataclasses import dataclass, field

import anthropic

from config import CLAUDE_MODEL, MAX_QUERY_ITERATIONS
from tools.fhir_tools import FHIR_TOOL_DEFINITIONS, execute_tool_calls
from tools.fhir_resource_index import get_resource_table_text

# Load system prompt template
_PROMPT_PATH = os.path.join(os.path.dirname(__file__), "../prompts/query_agent_system.txt")
with open(_PROMPT_PATH) as f:
    _SYSTEM_TEMPLATE = f.read()

_FHIR_TABLE = get_resource_table_text()
SYSTEM_PROMPT = _SYSTEM_TEMPLATE.replace("{FHIR_RESOURCE_TABLE}", _FHIR_TABLE)

client = anthropic.Anthropic()


@dataclass
class QueryAgentResult:
    plan_steps: list = field(default_factory=list)
    retrieved_resources: list = field(default_factory=list)
    retrieved_resource_ids: list = field(default_factory=list)
    api_calls_made: list = field(default_factory=list)
    iteration_count: int = 0
    raw_output: str = ""
    error: str = ""


def _build_user_prompt(question: str, patient_context: dict, feedback: str = None) -> str:
    subject_id = patient_context.get("subject_id", "unknown")
    prompt = f"Clinical Question: {question}\n\nPatient subject_id: {subject_id}"
    if feedback:
        prompt += f"\n\n## Refinement Feedback from Verification Agent\n{feedback}\n\nPlease revise your retrieval plan to address these issues."
    return prompt


def _parse_output(raw_text: str) -> dict:
    """Extract the structured JSON output block from the model's final response."""
    # Look for a ```json ... ``` block
    match = re.search(r"```json\s*(\{.*?\})\s*```", raw_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Fallback: try to find any JSON object with retrieved_resource_ids
    match = re.search(r'(\{[^{}]*"retrieved_resource_ids"[^{}]*\})', raw_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    return {}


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
            messages.append({"role": "user", "content": tool_results})

            if not multi_turn:
                # Single-turn mode: force the model to produce the structured JSON summary.
                # Inject an explicit instruction so the model knows to output the JSON now,
                # and omit tools so it cannot issue another tool_use round.
                messages.append({
                    "role": "user",
                    "content": (
                        "You have completed your retrieval. "
                        "Now produce your final structured JSON output exactly as specified "
                        "in the system prompt (the ```json block with plan_steps, "
                        "retrieved_resource_ids, retrieved_resources_summary, and "
                        "retrieved_resources). Do not call any more tools."
                    ),
                })
                response = client.messages.create(
                    model=CLAUDE_MODEL,
                    system=SYSTEM_PROMPT,
                    messages=messages,
                    max_tokens=4096,
                )
                if response.stop_reason != "end_turn":
                    result.error = f"Unexpected stop_reason in single-turn mode: {response.stop_reason}"
                    break

        if response.stop_reason == "end_turn":
            raw_text = _extract_text(response.content)
            result.raw_output = raw_text
            parsed = _parse_output(raw_text)

            result.plan_steps = parsed.get("plan_steps", [])
            result.retrieved_resource_ids = parsed.get("retrieved_resource_ids", [])
            result.retrieved_resources = parsed.get("retrieved_resources", [])
            break

        if response.stop_reason not in ("tool_use", "end_turn"):
            result.error = f"Unexpected stop_reason: {response.stop_reason}"
            break

    return result
