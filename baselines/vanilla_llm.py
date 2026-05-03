"""
Vanilla LLM Baseline — answers clinical questions without any FHIR data retrieval.
Uses Claude with a zero-shot prompt (no tools, no FHIR access).
"""

from dataclasses import dataclass, field

from config import CLAUDE_MODEL, make_anthropic_client

client = make_anthropic_client()

SYSTEM_PROMPT = (
    "You are a clinical assistant. Answer the following clinical question as concisely as possible. "
    "Provide only the answer — a number, date (YYYY-MM-DD), count, yes/no, or short phrase. "
    "Do not explain your reasoning."
)


@dataclass
class VanillaResult:
    answer: str = ""
    retrieved_resource_ids: list = field(default_factory=list)
    total_llm_calls: int = 1
    refinement_rounds: int = 0
    error: str = ""


def run(question: str, patient_context: dict = None) -> VanillaResult:
    result = VanillaResult()
    try:
        response = client.messages.create(
            model=CLAUDE_MODEL,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": question}],
            max_tokens=256,
        )
        result.answer = response.content[0].text.strip()
    except Exception as e:
        result.error = str(e)
        result.answer = "error"
    return result
