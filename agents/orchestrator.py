"""
Orchestrator — runs the full TRIAGE-FHIR pipeline.

Pipeline:
    Query Agent → Verification Agent → (refine loop) → Reasoning Agent

Ablation flags:
    use_verification=False  → skip Verification Agent (Ablation 1)
    multi_turn=False        → Query Agent runs single-turn (Ablation 2)
"""

from dataclasses import dataclass, field

from config import MAX_REFINEMENT_ROUNDS
from agents.query_agent import QueryAgentResult, run_query_agent
from agents.verification_agent import VerificationResult, run_verification_agent
from agents.reasoning_agent import ReasoningAgentResult, run_reasoning_agent
from tools.fhir_client import get_client


@dataclass
class PipelineResult:
    question: str = ""
    patient_subject_id: str = ""

    # Per-agent outputs
    query_result: QueryAgentResult = None
    verification_result: VerificationResult = None
    reasoning_result: ReasoningAgentResult = None

    # Final answer (convenience alias)
    answer: str = ""
    audit_trace: str = ""

    # Metadata
    retrieved_resource_ids: list = field(default_factory=list)
    refinement_rounds: int = 0
    total_llm_calls: int = 0
    error: str = ""


def run_pipeline(
    question: str,
    patient_context: dict,
    use_verification: bool = True,
    multi_turn: bool = True,
    on_progress=None,
) -> PipelineResult:
    """
    Run the full TRIAGE-FHIR pipeline on a clinical question.

    Args:
        question: Natural language clinical question.
        patient_context: Dict with at minimum {'subject_id': '10006'}.
        use_verification: If False, skip the Verification Agent (Ablation 1).
        multi_turn: If False, use single-turn Query Agent mode (Ablation 2).

    Returns:
        PipelineResult with the final answer, audit trace, and intermediate outputs.
    """
    result = PipelineResult(
        question=question,
        patient_subject_id=patient_context.get("subject_id", ""),
    )

    # Pre-resolve the FHIR Patient id once and inject it into the Query Agent user prompt
    # ("Patient FHIR UUID (pre-resolved): …") so the model can skip get_patient_fhir_id
    # and use consistent, correct patient reference parameters on every search.
    # (Single-turn needs this to fit retrieval in one batch; multi-turn also benefits by
    # not wasting turns on ID resolution and by avoiding mismatched / bare 'patient' params.)
    if "fhir_id" not in patient_context and patient_context.get("subject_id"):
        fhir_id = get_client().get_patient_fhir_id(patient_context.get("subject_id", ""))
        if fhir_id:
            patient_context = {**patient_context, "fhir_id": fhir_id}

    feedback = None
    query_result = None
    verification_result = VerificationResult()  # Default: VALID
    llm_calls = 0

    for round_num in range(MAX_REFINEMENT_ROUNDS):
        # ── Step 1: Query Agent ─────────────────────────────────────────────
        if on_progress:
            if round_num == 0:
                on_progress("query", "Querying FHIR server...")
            else:
                on_progress("refine", f"Refining query (round {round_num + 1})...")
        query_result = run_query_agent(
            question,
            patient_context,
            feedback=feedback,
            multi_turn=multi_turn,
        )
        llm_calls += query_result.iteration_count

        # ── Step 2: Verification Agent ──────────────────────────────────────
        if use_verification:
            if on_progress:
                on_progress("verify", "Verifying retrieved data...")
            verification_result = run_verification_agent(question, query_result)
            llm_calls += 1
            result.refinement_rounds = round_num + 1

            if verification_result.status == "VALID":
                break
            feedback = verification_result.feedback
        else:
            result.refinement_rounds = 1
            break

    result.query_result = query_result
    result.verification_result = verification_result

    # ── Step 3: Reasoning Agent ─────────────────────────────────────────────
    if on_progress:
        on_progress("reason", "Reasoning over evidence...")
    reasoning_result = run_reasoning_agent(question, query_result, verification_result)
    llm_calls += 1

    result.reasoning_result = reasoning_result
    result.answer = reasoning_result.answer
    result.audit_trace = reasoning_result.audit_trace
    result.retrieved_resource_ids = query_result.retrieved_resource_ids if query_result else []
    result.total_llm_calls = llm_calls

    return result
