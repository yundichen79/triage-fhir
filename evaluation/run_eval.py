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
import errno
import json
import os
import sys
import time
from datetime import datetime

from tqdm import tqdm

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.metrics import compute_metrics

EVAL_DATA_PATH = os.path.join(os.path.dirname(__file__), "../data/processed/eval_questions_synthea.json")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "../results")

_MAX_RETRIES_HELP = (
    "On a transient error (e.g. connection, timeout, DNS), re-run the same question up to this "
    "many additional times before recording an error, with exponential backoff between attempts. "
    "0 means no retries. Use a positive value when the network can drop and recover without restarting the script."
)

# errno values for typical network / transport problems (not all exist on all platforms)
_os_errnos: set = set()
for _name in (
    "EPIPE", "ETIMEDOUT", "ECONNABORTED", "ECONNREFUSED", "ECONNRESET", "EHOSTUNREACH", "ENETUNREACH",
    "ENETDOWN", "EHOSTDOWN", "ENOTCONN",
):
    _c = getattr(errno, _name, None)
    if _c is not None:
        _os_errnos.add(_c)


def _is_transient_error(exc: BaseException) -> bool:
    """Network / service-unavailable style failures we should retry. Not auth or program bugs."""
    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
        return False
    for typ in (
        BrokenPipeError,
        ConnectionError,
        ConnectionAbortedError,
        ConnectionRefusedError,
        ConnectionResetError,
        TimeoutError,
    ):
        if isinstance(exc, typ):
            return True
    if isinstance(exc, OSError) and exc.errno is not None and exc.errno in _os_errnos:
        return True
    for mod_name, types in (
        (
            "httpx",
            (
                "TimeoutException", "ConnectError", "ReadError", "WriteError", "NetworkError",
                "RemoteProtocolError", "PoolTimeout", "ReadTimeout", "ConnectTimeout", "UnattachedStream",
            ),
        ),
        (
            "httpcore",
            ("ReadTimeout", "ConnectError", "ConnectTimeout", "WriteError", "ReadError"),
        ),
    ):
        try:
            m = __import__(mod_name, fromlist=types)  # noqa: PLC0415
        except ImportError:
            continue
        for tname in types:
            t = getattr(m, tname, None)
            if t is not None and isinstance(exc, t):
                return True
    try:
        import requests  # noqa: PLC0415

        if isinstance(
            exc,
            (
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ReadTimeout,
                requests.exceptions.ConnectTimeout,
            ),
        ):
            return True
    except ImportError:
        pass
    s = f"{type(exc).__name__} {exc!s}".lower()
    for needle in (
        "connection", "timeout", "timed out", "name or service not known", "getaddrinfo", "econn",
        "read operation timed out", "remotely closed", "connection reset", "eai_", "temporarily",
        "name resolution",         "unreachable", "10054", "10053",  # common Windows socket
        "429", "rate limit", "too many requests", "overloaded", "service unavailable", "bad gateway", "503", "502",
    ):
        if needle in s:
            return True
    return False


def _truncate(s: str, n: int = 100) -> str:
    t = (s or "").replace("\n", " ").strip()
    if len(t) <= n:
        return t
    return t[:n] + "..."


def _print_question_result(
    i: int,
    n_q: int,
    qid: str,
    m: dict,
    elapsed: float,
    pred: str,
    truth: str,
    n_attempts: int,
) -> None:
    line1 = (
        f"[{i+1:>3}/{n_q}]  {qid:20}  P={m['retrieval_precision']:.3f}  R={m['retrieval_recall']:.3f}  "
        f"F1={m['retrieval_f1']:.3f}  answer_ok={m['answer_correctness']}"
    )
    if n_attempts > 1:
        line1 += f"  (attempts={n_attempts})"
    line1 += f"  {elapsed:.1f}s"
    tqdm.write(line1)
    tqdm.write(f"         pred:  {_truncate(pred, 120)}")
    tqdm.write(f"         truth: {_truncate(truth, 120)}")


def _compute_aggregate(args_system: str, results: list) -> dict:
    n = len(results)
    if n == 0:
        return {
            "system": args_system,
            "n_questions": 0,
            "n_errors": 0,
            "mean_retrieval_precision": 0.0,
            "mean_retrieval_recall": 0.0,
            "mean_retrieval_f1": 0.0,
            "answer_correctness": 0.0,
            "mean_refinement_rounds": 0.0,
            "mean_llm_calls": 0.0,
            "timestamp": datetime.now().isoformat(),
        }
    err = sum(1 for r in results if (r.get("predicted_answer") or "") == "error")
    return {
        "system": args_system,
        "n_questions": n,
        "n_errors": err,
        "timestamp": datetime.now().isoformat(),
        "mean_retrieval_precision": sum(r["retrieval_precision"] for r in results) / n,
        "mean_retrieval_recall": sum(r["retrieval_recall"] for r in results) / n,
        "mean_retrieval_f1": sum(r["retrieval_f1"] for r in results) / n,
        "answer_correctness": sum(r["answer_correctness"] for r in results) / n,
        "mean_refinement_rounds": sum(r["refinement_rounds"] for r in results) / n,
        "mean_llm_calls": sum(r["total_llm_calls"] for r in results) / n,
    }


def _save_output(path: str, args_system: str, results: list, partial: bool) -> None:
    payload: dict = {"aggregate": _compute_aggregate(args_system, results), "results": results}
    if partial:
        payload["interrupted"] = True
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


_FHIR_SYSTEMS = {"triage_fhir", "no_verification", "single_turn", "single_agent"}


def _check_fhir_server(fhir_base_url: str) -> None:
    """Abort immediately if the FHIR server is unreachable.

    Called before the eval loop so we don't burn API credits on questions
    that will all return 'insufficient data' because the FHIR server is down.
    """
    import requests as _req
    try:
        r = _req.get(f"{fhir_base_url}/metadata", timeout=8,
                     headers={"Accept": "application/fhir+json"})
        if r.ok:
            return  # server is up
        msg = f"HTTP {r.status_code}"
    except Exception as exc:
        msg = str(exc)

    print(
        f"\n{'='*60}\n"
        f"ERROR: FHIR server is not reachable at {fhir_base_url}\n"
        f"  Reason: {msg}\n\n"
        f"Start the HAPI FHIR server before running eval:\n"
        f"  cd fhir_server && docker compose up -d\n"
        f"  # wait ~60 s, then re-run this script\n"
        f"{'='*60}\n",
        file=sys.stderr,
    )
    sys.exit(1)


def load_eval_questions(path: str, n: int = None) -> list:
    with open(path) as f:
        questions = json.load(f)
    if n:
        questions = questions[:n]
    return questions


def _clean_ids(ids) -> list:
    """Strip None and non-string entries from a resource ID list."""
    return [rid for rid in (ids or []) if rid is not None]


def run_system(system: str, question: dict) -> dict:
    """Run a single question through the specified system."""
    q_text = question["question"]
    patient_ctx = {"subject_id": question.get("patient_subject_id", "")}

    if system == "triage_fhir":
        from agents.orchestrator import run_pipeline

        result = run_pipeline(q_text, patient_ctx, use_verification=True, multi_turn=True)
        return {
            "answer": result.answer,
            "resource_ids": _clean_ids(result.retrieved_resource_ids),
            "refinement_rounds": result.refinement_rounds,
            "total_llm_calls": result.total_llm_calls,
        }

    if system == "no_verification":
        from agents.orchestrator import run_pipeline

        result = run_pipeline(q_text, patient_ctx, use_verification=False, multi_turn=True)
        return {
            "answer": result.answer,
            "resource_ids": _clean_ids(result.retrieved_resource_ids),
            "refinement_rounds": result.refinement_rounds,
            "total_llm_calls": result.total_llm_calls,
        }

    if system == "single_turn":
        from agents.orchestrator import run_pipeline

        result = run_pipeline(q_text, patient_ctx, use_verification=True, multi_turn=False)
        return {
            "answer": result.answer,
            "resource_ids": _clean_ids(result.retrieved_resource_ids),
            "refinement_rounds": result.refinement_rounds,
            "total_llm_calls": result.total_llm_calls,
        }

    if system == "vanilla_llm":
        from baselines.vanilla_llm import run

        result = run(q_text, patient_ctx)
        return {
            "answer": result.answer,
            "resource_ids": [],
            "refinement_rounds": 0,
            "total_llm_calls": 1,
        }

    if system == "single_agent":
        from baselines.single_agent import run

        result = run(q_text, patient_ctx)
        return {
            "answer": result.answer,
            "resource_ids": _clean_ids(result.retrieved_resource_ids),
            "refinement_rounds": 1,
            "total_llm_calls": result.total_llm_calls,
        }

    raise ValueError(f"Unknown system: {system}")


# Metrics used for every error row — always zero regardless of truth IDs.
# compute_metrics([], [], "error", truth) would return precision=recall=1.0 for
# questions where truth_ids=[] (e.g. "not found" or "0" ground truths), falsely
# inflating aggregate scores for systems that error on those questions.
_ERROR_METRICS = {
    "retrieval_precision": 0.0,
    "retrieval_recall": 0.0,
    "retrieval_f1": 0.0,
    "answer_correctness": 0,
}


def _error_row(
    q: dict,
    attempts: int,
    elapsed: float,
    exc: Exception | None = None,
) -> dict:
    row: dict = {
        "question_id": q.get("id"),
        "question": q["question"],
        "patient_subject_id": q.get("patient_subject_id"),
        "ground_truth_answer": q.get("ground_truth_answer"),
        "predicted_answer": "error",
        "ground_truth_resource_ids": q.get("ground_truth_resource_ids", []),
        "predicted_resource_ids": [],
        "refinement_rounds": 0,
        "total_llm_calls": 0,
        "elapsed_seconds": round(elapsed, 2),
        "retry_attempts": attempts,
        **_ERROR_METRICS,
    }
    if exc is not None:
        row["error_type"] = type(exc).__name__
        row["error_detail"] = str(exc)
    return row


def _run_with_transient_retry(
    i: int,
    n: int,
    system: str,
    q: dict,
    print_each: bool,
    max_transient_retries: int,
    retry_base_delay: float,
) -> tuple[dict, int]:
    """
    Run one eval question. `max_transient_retries` = extra tries after the first
    (total attempts = 1 + max_transient_retries, all must fail transient to exhaust).
    """
    max_tries = 1 + max(0, int(max_transient_retries))
    t_start = time.time()
    for attempt in range(1, max_tries + 1):
        try:
            output = run_system(system, q)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            elapsed = time.time() - t_start
            if not _is_transient_error(e):
                tqdm.write(
                    f"ERROR (non-retrying) {q.get('id')!s} — {type(e).__name__}: {e!s}"
                )
                if print_each:
                    _print_question_result(
                        i, n, str(q.get("id", "")),
                        _ERROR_METRICS, elapsed, "error", str(q.get("ground_truth_answer", "")),
                        attempt,
                    )
                return _error_row(q, attempt, elapsed, e), 1
            if attempt >= max_tries:
                tqdm.write(
                    f"ERROR (transient, {max_tries} tries) {q.get('id')!s}: {e!s}"
                )
                if print_each:
                    _print_question_result(
                        i, n, str(q.get("id", "")),
                        _ERROR_METRICS, elapsed, "error", str(q.get("ground_truth_answer", "")),
                        attempt,
                    )
                return _error_row(q, attempt, elapsed, e), 1
            wait = min(300.0, float(retry_base_delay) * (2 ** (attempt - 1)))
            tqdm.write(
                f"Transient error {q.get('id')!s} (try {attempt}/{max_tries}): {e!s} — sleep {wait:.0f}s then retry…"
            )
            time.sleep(wait)
            continue

        elapsed = time.time() - t_start
        m = compute_metrics(
            output["resource_ids"],
            q.get("ground_truth_resource_ids", []),
            output["answer"],
            q.get("ground_truth_answer", ""),
        )
        if print_each:
            _print_question_result(
                i, n, str(q.get("id", "")),
                m, elapsed, output["answer"],
                str(q.get("ground_truth_answer", "")),
                attempt,
            )
        return {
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
            "retry_attempts": attempt,
            **m,
        }, 0

    return _error_row(q, max_tries, time.time() - t_start), 1


def _running_line_so_far(results: list) -> str:
    n = len(results)
    if n == 0:
        return "running: (no results yet)"
    p = sum(r["retrieval_precision"] for r in results) / n
    r = sum(r["retrieval_recall"] for r in results) / n
    f1 = sum(r["retrieval_f1"] for r in results) / n
    ac = sum(r["answer_correctness"] for r in results) / n
    return f"         running means so far: P={p:.3f}  R={r:.3f}  F1={f1:.3f}  answer_ok={ac:.3f}  (n={n})"


def main():
    parser = argparse.ArgumentParser(
        description="TRIAGE-FHIR batch eval with per-question metrics and transient-error retries",
    )
    parser.add_argument(
        "--system",
        required=True,
        choices=["triage_fhir", "no_verification", "single_turn", "vanilla_llm", "single_agent"],
    )
    parser.add_argument("--n", type=int, default=50, help="Number of questions to evaluate")
    parser.add_argument("--data", default=EVAL_DATA_PATH, help="Path to eval_questions.json")
    parser.add_argument("--output", default=None, help="Output JSON path (default: results/{system}_{n}.json)")
    parser.add_argument(
        "--delay", type=float, default=30.0,
        help="Seconds to sleep between questions to avoid rate limits (default: 30)",
    )
    parser.add_argument(
        "--initial-delay", type=float, default=60.0,
        help="Seconds to wait before the first question (default: 60)",
    )
    parser.add_argument(
        "--transient-retries", type=int, default=8, metavar="N", help=_MAX_RETRIES_HELP,
    )
    parser.add_argument(
        "--retry-base-delay", type=float, default=5.0,
        help="Base seconds for exponential backoff after a transient error (default: 5, capped at 300s)",
    )
    parser.add_argument(
        "--no-per-question-print", action="store_true",
        help="Do not print per-question P/R/F1, answer match, and pred vs truth (tqdm bar only)",
    )
    args = parser.parse_args()

    print_each = not args.no_per_question_print

    os.makedirs(RESULTS_DIR, exist_ok=True)
    output_path = args.output or os.path.join(RESULTS_DIR, f"{args.system}_{args.n}.json")

    # Pre-flight: abort early if FHIR server is down (would produce 'insufficient data' for every question)
    if args.system in _FHIR_SYSTEMS:
        from config import FHIR_BASE_URL
        _check_fhir_server(FHIR_BASE_URL)

    print(f"Loading questions from {args.data}...")
    questions = load_eval_questions(args.data, args.n)
    n_q = len(questions)

    print(f"Running {n_q} questions with system: {args.system}", end="")
    if args.transient_retries > 0:
        print(f" (up to {1 + args.transient_retries} attempts per question on transient errors)", end="")
    print()
    if print_each:
        print("Per-question: P/R/F1, answer_ok (1/0), elapsed; pred and truth; then running means so far.\n")

    if args.initial_delay > 0:
        print(f"Waiting {args.initial_delay:.0f}s before first question (rate-limit cooldown)...")
        time.sleep(args.initial_delay)

    results = []
    errors = 0
    try:
        for i, q in enumerate(tqdm(questions, desc=args.system)):
            if i > 0 and args.delay > 0:
                time.sleep(args.delay)
            row, err = _run_with_transient_retry(
                i, n_q, args.system, q, print_each,
                args.transient_retries, args.retry_base_delay,
            )
            results.append(row)
            errors += err
            if print_each:
                tqdm.write(_running_line_so_far(results))
    except KeyboardInterrupt:
        part_path = output_path[:-5] + ".partial.json" if output_path.endswith(".json") else f"{output_path}.partial"
        _save_output(part_path, args.system, results, partial=True)
        print(
            f"\nKeyboardInterrupt — saved {len(results)} completed result(s) to: {part_path}\n"
            f"(file includes aggregate over completed rows only. Re-run the script to continue from scratch for remaining IDs.)\n",
            file=sys.stderr,
        )
        raise

    ag = _compute_aggregate(args.system, results)
    output_data = {"aggregate": ag, "results": results}
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\n{'='*50}")
    print(f"System:            {args.system}")
    print(f"Questions:         {len(results)} ({errors} errors)")
    print(f"Retrieval Prec:    {ag['mean_retrieval_precision']:.3f}")
    print(f"Retrieval Recall:  {ag['mean_retrieval_recall']:.3f}")
    print(f"Retrieval F1:      {ag['mean_retrieval_f1']:.3f}")
    print(f"Answer Correct:    {ag['answer_correctness']:.3f}")
    print(f"Saved to:          {output_path}")


if __name__ == "__main__":
    main()