import os
import anthropic
from dotenv import load_dotenv, find_dotenv

# find_dotenv() walks up from the current file's directory until it finds .env,
# so the key is loaded regardless of which directory the script is run from.
load_dotenv(find_dotenv(usecwd=False, raise_error_if_not_found=False))

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
FHIR_BASE_URL = os.getenv("FHIR_BASE_URL", "http://localhost:8080/fhir")


def _anthropic_api_key() -> str | None:
    """Fresh read so a key set after import is still visible."""
    key = os.getenv("ANTHROPIC_API_KEY")
    if key is None:
        return None
    key = key.strip()
    return key or None

CLAUDE_MODEL = "claude-haiku-4-5-20251001"

MAX_REFINEMENT_ROUNDS = 2
MAX_QUERY_ITERATIONS = 4
FHIR_DEFAULT_COUNT = 50


def make_anthropic_client() -> anthropic.Anthropic:
    """Return an Anthropic client with aggressive retry for rate-limit errors.

    max_retries=8 gives ~128 s of exponential backoff before giving up,
    which is enough to ride out a 30k-tokens/min sliding window.
    """
    api_key = _anthropic_api_key()
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is missing or empty. This repo only reads it from the "
            "process environment or a `.env` file at the project root (loaded by config.py). "
            "evaluation/run_eval.py does not accept an API key as a CLI argument.\n\n"
            "Fix one of:\n"
            "  • export ANTHROPIC_API_KEY='sk-ant-api03-...'\n"
            "    then: python evaluation/run_eval.py --system triage_fhir --n 50\n"
            "  • One-shot: ANTHROPIC_API_KEY='sk-ant-api03-...' python evaluation/run_eval.py ...\n"
            "  • Put ANTHROPIC_API_KEY=... in `.env` in the project root (copy from .env.example).\n\n"
            "If you used a key *after* the script name, the shell treats that as a script argument, "
            "not an env var — use the forms above."
        )
    return anthropic.Anthropic(api_key=api_key, max_retries=8)
