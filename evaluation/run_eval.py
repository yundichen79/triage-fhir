"""
Batch evaluation runner for TRIAGE-FHIR.

Usage:
    python evaluation/run_eval.py --system triage_fhir --n 50
    python evaluation/run_eval.py --system vanilla_llm --n 50
    python evaluation/run_eval.py --system single_agent --n 50
    python evaluation/run_eval.py --system no_verification --n 50
    python evaluation/run_eval.py --system single_turn --n 50

Results are saved to results/{system}_{n}.json
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

from tqdm import tqdm

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.metrics import compute_metrics

EVAL_DATA_PATH = os.path.join(os.path.dirname(__file__), "../data/processed/eval_questions.json")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "../results")


def load_eval_questions(path: str, n: int = None) -> list:
    with open(path) as f:
        questions = json.load(f)
    if n:
        questions = questions[:n]
    return questions


def run_system(system: str, question: dict) -> dict:
    """Run a single question through the specified system."""
    q_text = question["question"]
    patient_ctx = {"subject_id": question.get("patient_subject_id", "")}

    if system == "triage_fhir":
        from agents.orchestrator import run_pipeline
        result = run_pipeline(q_text, patient_ctx, use_verification=True, multi_turn=True)
        return {
            "answer": result.answer,
            "resource_ids": result.retrieved_resource_ids,
            "refinement_rounds": result.refinement_rounds,
            "total_llm_calls": result.total_llm_calls,
        }

    elif system == "no_verification":
        from agents.orchestrator import run_pipeline
        result = run_pipeline(q_text, patient_ctx, use_verification=False, multi_turn=True)
        return {
            "answer": result.answer,
            "resource_ids": result.retrieved_resource_ids,
            "refinement_rounds": result.refinement_rounds,
            "total_llm_calls": result.total_llm_calls,
        }

    elif system == "single_turn":
        from agents.orchestrator import run_pipeline
        result = run_pipeline(q_text, patient_ctx, use_verification=True, multi_turn=False)
        return {
            "answer": result.answer,
            "resource_ids": result.retrieved_resource_ids,
            "refinement_rounds": result.refinement_rounds,
            "total_llm_calls": result.total_llm_calls,
        }

    elif system == "vanilla_llm":
        from baselines.vanilla_llm import run
        result = run(q_text, patient_ctx)
        return {
            "answer": result.answer,
            "resource_ids": [],
            "refinement_rounds": 0,
            "total_llm_calls": 1,
        }

    elif system == "single_agent":
        from baselines.single_agent import run
        result = run(q_text, patient_ctx)
        return {
            "answer": result.answer,
            "resource_ids": result.retrieved_resource_ids,
            "refinement_rounds": 1,
            "total_llm_calls": result.total_llm_calls,
        }

    else:
        raise ValueError(f"Unknown system: {system}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True,
                        choices=["triage_fhir", "no_verification", "single_turn", "vanilla_llm", "single_agent"])
    parser.add_argument("--n", type=int, default=50, help="Number of questions to evaluate")
    parser.add_argument("--data", default=EVAL_DATA_PATH, help="Path to eval_questions.json")
    parser.add_argument("--output", default=None, help="Output JSON path (default: results/{system}_{n}.json)")
    parser.add_argument("--delay", type=float, default=30.0,
                        help="Seconds to sleep between questions to avoid rate limits (default: 30)")
    parser.add_argument("--initial-delay", type=float, default=60.0,
                        help="Seconds to wait before the first question (default: 60, lets the "
                             "token-per-minute window reset after a previous run)")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    output_path = args.output or os.path.join(RESULTS_DIR, f"{args.system}_{args.n}.json")

    print(f"Loading questions from {args.data}...")
    questions = load_eval_questions(args.data, args.n)
    print(f"Running {len(questions)} questions with system: {args.system}")

    if args.initial_delay > 0:
        print(f"Waiting {args.initial_delay:.0f}s before first question (rate-limit cooldown)...")
        time.sleep(args.initial_delay)

    results = []
    errors = 0

    for i, q in enumerate(tqdm(questions, desc=args.system)):
        if i > 0 and args.delay > 0:
            time.sleep(args.delay)

        t_start = time.time()
        try:
            output = run_system(args.system, q)
        except Exception as e:
            print(f"\nERROR on question {q.get('id')}: {e}")
            output = {"answer": "error", "resource_ids": [], "refinement_rounds": 0, "total_llm_calls": 0}
            errors += 1

        elapsed = time.time() - t_start
        m = compute_metrics(
            output["resource_ids"],
            q.get("ground_truth_resource_ids", []),
            output["answer"],
            q.get("ground_truth_answer", ""),
        )

        results.append({
            "question_id": q.get("id"),
            "question": q["question"],
            "patient_subject_id": q.get("patient_subject_id"),
            "ground_truth_answer": q.get("ground_truth_answer"),
            "predicted_answer": output["answer"],
            "ground_truth_resource_ids": q.get("ground_truth_resource_ids", []),
            "predicted_resource_ids": output["resource_ids"],
            "refinement_rounds": output["refinement_rounds"],
            "total_llm_calls": output["total_llm_calls"],
            "elapsed_seconds": round(elapsed, 2),
            **m,
        })

    # Compute aggregate metrics
    n = len(results)
    agg = {
        "system": args.system,
        "n_questions": n,
        "n_errors": errors,
        "timestamp": datetime.now().isoformat(),
        "mean_retrieval_precision": sum(r["retrieval_precision"] for r in results) / n,
        "mean_retrieval_recall": sum(r["retrieval_recall"] for r in results) / n,
        "mean_retrieval_f1": sum(r["retrieval_f1"] for r in results) / n,
        "answer_correctness": sum(r["answer_correctness"] for r in results) / n,
        "mean_refinement_rounds": sum(r["refinement_rounds"] for r in results) / n,
        "mean_llm_calls": sum(r["total_llm_calls"] for r in results) / n,
    }

    output_data = {"aggregate": agg, "results": results}
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\n{'='*50}")
    print(f"System:            {args.system}")
    print(f"Questions:         {n} ({errors} errors)")
    print(f"Retrieval Prec:    {agg['mean_retrieval_precision']:.3f}")
    print(f"Retrieval Recall:  {agg['mean_retrieval_recall']:.3f}")
    print(f"Retrieval F1:      {agg['mean_retrieval_f1']:.3f}")
    print(f"Answer Correct:    {agg['answer_correctness']:.3f}")
    print(f"Saved to:          {output_path}")


if __name__ == "__main__":
    main()
