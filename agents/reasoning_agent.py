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
    return f"""## Clinical Question
{question}

## Verification Status
Status: {verification.status}
Confidence: {verification.confidence}
Issues noted: {json.dumps(verification.issues)}

## Retrieved Resource IDs
{json.dumps(query_result.retrieved_resource_ids, indent=2)}

## Retrieved FHIR Resources (Full JSON)
{json.dumps(query_result.retrieved_resources, indent=2, default=str)}
"""


def _parse_answer(raw_text: str) -> tuple[str, str]:
    """
    Extract the ANSWER and DERIVATION from the model's output.
    Returns (answer, audit_trace).
    """
    # Extract ANSWER line
    answer = ""
    match = re.search(r"ANSWER:\s*(.+?)(?:\n|$)", raw_text)
    if match:
        answer = match.group(1).strip()

    # Extract DERIVATION block (everything between DERIVATION: and ANSWER:)
    audit_trace = ""
    deriv_match = re.search(r"DERIVATION:\s*(.*?)(?=ANSWER:|$)", raw_text, re.DOTALL)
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

    if not query_result.retrieved_resources and not query_result.retrieved_resource_ids:
        result.answer = "insufficient data"
        result.audit_trace = "No FHIR resources were retrieved to reason over."
        return result

    response = client.messages.create(
        model=CLAUDE_MODEL,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": _build_user_prompt(question, query_result, verification)}],
        max_tokens=2048,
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
