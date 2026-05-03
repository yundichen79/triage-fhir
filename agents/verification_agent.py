"""
Verification Agent — Agent 2 of TRIAGE-FHIR.

Validates whether retrieved FHIR resources are sufficient and correct to answer
the clinical question. Returns a verification report with status and feedback.
"""

import json
import re
import os
from dataclasses import dataclass

import anthropic

from config import CLAUDE_MODEL, make_anthropic_client
from agents.query_agent import QueryAgentResult

_PROMPT_PATH = os.path.join(os.path.dirname(__file__), "../prompts/verification_agent_system.txt")
with open(_PROMPT_PATH) as f:
    SYSTEM_PROMPT = f.read()

client = make_anthropic_client()


@dataclass
class VerificationResult:
    status: str = "VALID"          # "VALID" or "NEEDS_REFINEMENT"
    issues: list = None
    feedback: str = ""
    confidence: float = 1.0
    raw_output: str = ""
    error: str = ""

    def __post_init__(self):
        if self.issues is None:
            self.issues = []


def _build_user_prompt(question: str, query_result: QueryAgentResult) -> str:
    return f"""## Clinical Question
{question}

## Retrieval Plan Executed
{json.dumps(query_result.plan_steps, indent=2)}

## Retrieved Resource IDs
{json.dumps(query_result.retrieved_resource_ids, indent=2)}

## Retrieved Resources (Summary)
{query_result.retrieved_resources_summary if hasattr(query_result, 'retrieved_resources_summary') else 'See resources below'}

## Retrieved Resources (Full JSON, first 10)
{json.dumps(query_result.retrieved_resources[:10], indent=2, default=str)}
"""


def _parse_verification_output(raw_text: str) -> dict:
    """Extract the JSON verification report from a ```json ... ``` block (nested objects safe)."""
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

    match = re.search(r'(\{[^{}]*"status"[^{}]*\})', raw_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    return {}


def run_verification_agent(question: str, query_result: QueryAgentResult) -> VerificationResult:
    """
    Run the Verification Agent on the query results.

    Args:
        question: The original clinical question.
        query_result: Output from the Query Agent.

    Returns:
        VerificationResult with status and optional feedback.
    """
    result = VerificationResult()

    # Short-circuit only when the query agent produced *nothing at all*: no IDs, no summary,
    # and no plan steps. This indicates the retrieval never ran (API error, parse failure, etc.).
    # Do NOT short-circuit when a summary is present — a search that returned total=0 is a
    # valid outcome (patient has no matching records) and should be verified by the LLM.
    summary = getattr(query_result, "retrieved_resources_summary", "") or ""
    plan = getattr(query_result, "plan_steps", []) or []
    if not query_result.retrieved_resource_ids and not summary and not plan and not query_result.error:
        result.status = "NEEDS_REFINEMENT"
        result.issues = ["No resources were retrieved and no retrieval summary was produced."]
        result.feedback = (
            "The Query Agent retrieved no resources and left the summary empty. "
            "Re-examine the search parameters: try removing the LOINC code filter, "
            "use a broader date range, or verify the patient ID was resolved correctly."
        )
        result.confidence = 0.0
        return result

    response = client.messages.create(
        model=CLAUDE_MODEL,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": _build_user_prompt(question, query_result)}],
        max_tokens=1024,
    )

    raw_text = ""
    for block in response.content:
        if hasattr(block, "type") and block.type == "text":
            raw_text += block.text

    result.raw_output = raw_text
    parsed = _parse_verification_output(raw_text)

    result.status = parsed.get("status", "VALID")
    result.issues = parsed.get("issues", [])
    result.feedback = parsed.get("feedback", "")
    result.confidence = parsed.get("confidence", 0.5)

    if not parsed:
        result.error = "Could not parse verification output"
        result.status = "VALID"  # Fail open — proceed to reasoning

    return result
