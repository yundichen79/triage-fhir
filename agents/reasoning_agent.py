"""
Reasoning Agent — Agent 3 of TRIAGE-FHIR.

Synthesizes verified FHIR evidence into a concise clinical answer with an
audit trace citing exact FHIR Resource IDs.
"""

import json
import re
import os
from dataclasses import dataclass, field

import anthropic

from config import CLAUDE_MODEL, make_anthropic_client
from agents.query_agent import QueryAgentResult
from agents.verification_agent import VerificationResult

_PROMPT_PATH = os.path.join(os.path.dirname(__file__), "../prompts/reasoning_agent_system.txt")
with open(_PROMPT_PATH) as f:
    SYSTEM_PROMPT = f.read()

client = make_anthropic_client()


@dataclass
class ReasoningAgentResult:
    answer: str = ""
    audit_trace: str = ""
    cited_resource_ids: list = field(default_factory=list)
    raw_output: str = ""
    error: str = ""


def _build_user_prompt(
    question: str,
    query_result: QueryAgentResult,
    verification: VerificationResult,
) -> str:
    summary = getattr(query_result, "retrieved_resources_summary", "") or ""
    plan = getattr(query_result, "plan_steps", []) or []
    # Cap to 15 resources so the reasoning agent context stays within a workable size.
    # The retrieval summary already contains counts and key values for the rest.
    resources = (query_result.retrieved_resources or [])[:15]
    return f"""## Clinical Question
{question}

## Verification Status
Status: {verification.status}
Confidence: {verification.confidence}
Issues noted: {json.dumps(verification.issues)}

## Query Agent Plan & Summary
{json.dumps(plan, indent=2, default=str)}
{("Retrieval summary: " + summary) if summary else ""}

## Retrieved Resource IDs
{json.dumps(query_result.retrieved_resource_ids, indent=2)}

## Retrieved FHIR Resources (Full JSON, up to 15)
{json.dumps(resources, indent=2, default=str)}
"""


def _parse_answer(raw_text: str) -> tuple[str, str]:
    """
    Extract the ANSWER and DERIVATION from the model's output.
    Returns (answer, audit_trace).
    """
    def _clean(s: str) -> str:
        """Strip markdown decoration and surrounding whitespace."""
        return re.sub(r"^[\s*_`'\"]+|[\s*_`'\"]+$", "", s.strip()).strip()

    answer = ""
    # Primary: handle "ANSWER: value" on the same line, with optional markdown bold/italic
    # around the ANSWER label (e.g. **ANSWER:** value, **ANSWER: value**)
    match = re.search(r"\*{0,2}ANSWER\*{0,2}:?\s*([^\n]+)", raw_text, re.IGNORECASE)
    if match:
        answer = _clean(match.group(1))

    # Fallback: value on the line immediately after ANSWER: (model put a line break)
    if not answer:
        match2 = re.search(r"\*{0,2}ANSWER\*{0,2}:?\s*\n+\s*([^\n]+)", raw_text, re.IGNORECASE)
        if match2:
            answer = _clean(match2.group(1))

    # Extract DERIVATION block (everything between DERIVATION: and ANSWER:)
    audit_trace = ""
    deriv_match = re.search(r"DERIVATION:\s*(.*?)(?=\*{0,2}ANSWER|$)", raw_text, re.DOTALL)
    if deriv_match:
        audit_trace = deriv_match.group(1).strip()

    return answer, audit_trace


def _extract_cited_ids(audit_trace: str) -> list:
    """Find all ResourceType/id patterns cited in the audit trace."""
    pattern = r"\b(Patient|Observation|Condition|Encounter|MedicationRequest|MedicationAdministration|MedicationDispense|Medication|Procedure|Organization|Location)/([a-zA-Z0-9\-]+)\b"
    matches = re.findall(pattern, audit_trace)
    return list(set(f"{rtype}/{rid}" for rtype, rid in matches))


def run_reasoning_agent(
    question: str,
    query_result: QueryAgentResult,
    verification: VerificationResult,
) -> ReasoningAgentResult:
    """
    Run the Reasoning Agent to produce a final answer and audit trace.

    Args:
        question: The original clinical question.
        query_result: Output from the Query Agent.
        verification: Output from the Verification Agent.

    Returns:
        ReasoningAgentResult with answer, audit_trace, and cited resource IDs.
    """
    result = ReasoningAgentResult()

    summary = getattr(query_result, "retrieved_resources_summary", "") or ""
    plan = getattr(query_result, "plan_steps", []) or []
    if (not query_result.retrieved_resources
            and not query_result.retrieved_resource_ids
            and not summary
            and not plan):
        # Truly nothing happened — retrieval failed before any search ran.
        # "not found" is safe here because no search was attempted.
        result.answer = "not found"
        result.audit_trace = "No FHIR resources were retrieved and no search summary was produced."
        return result
    # When summary or plan is present (even with no resource bodies), the LLM must reason
    # over the question + summary to distinguish "0 active conditions" from "not found".

    response = client.messages.create(
        model=CLAUDE_MODEL,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": _build_user_prompt(question, query_result, verification)}],
        max_tokens=4096,
    )

    raw_text = ""
    for block in response.content:
        if hasattr(block, "type") and block.type == "text":
            raw_text += block.text

    result.raw_output = raw_text
    answer, audit_trace = _parse_answer(raw_text)
    result.answer = answer
    result.audit_trace = audit_trace
    result.cited_resource_ids = _extract_cited_ids(audit_trace)

    return result
