"""
Vanilla LLM Baseline — answers clinical questions without any FHIR data retrieval.
Uses GPT-4o (OpenAI) or Claude (Anthropic) with a zero-shot prompt.
"""

from dataclasses import dataclass, field
import openai
from config import OPENAI_API_KEY, GPT_MODEL

openai_client = openai.OpenAI(api_key=OPENAI_API_KEY)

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
        response = openai_client.chat.completions.create(
            model=GPT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            max_tokens=256,
            temperature=0,
        )
        result.answer = response.choices[0].message.content.strip()
    except Exception as e:
        result.error = str(e)
        result.answer = "error"
    return result
