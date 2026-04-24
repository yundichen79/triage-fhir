import os
import anthropic
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
FHIR_BASE_URL = os.getenv("FHIR_BASE_URL", "http://localhost:8080/fhir")

CLAUDE_MODEL = "claude-sonnet-4-6"
GPT_MODEL = "gpt-4o"

MAX_REFINEMENT_ROUNDS = 2
MAX_QUERY_ITERATIONS = 4
FHIR_DEFAULT_COUNT = 50


def make_anthropic_client() -> anthropic.Anthropic:
    """Return an Anthropic client with aggressive retry for rate-limit errors.

    max_retries=8 gives ~128 s of exponential backoff before giving up,
    which is enough to ride out a 30k-tokens/min sliding window.
    """
    return anthropic.Anthropic(max_retries=8)
