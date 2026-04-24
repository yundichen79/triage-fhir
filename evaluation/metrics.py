"""
Evaluation metrics matching the FHIR-AgentBench evaluation protocol.

Metrics:
  - Retrieval Precision = |predicted ∩ truth| / |predicted|
  - Retrieval Recall    = |predicted ∩ truth| / |truth|
  - Answer Correctness  = 1 if normalize(predicted) == normalize(truth) else 0
"""

import re
from datetime import datetime


# ─── Normalization ──────────────────────────────────────────────────────────

def normalize(text: str) -> str:
    """
    Normalize an answer string for comparison.
    Handles: lowercase, whitespace, numeric rounding, date canonicalization, unit stripping.
    """
    if not isinstance(text, str):
        text = str(text)

    text = text.strip().lower()

    # Strip common units
    units_pattern = r"\s*(mg/dl|mg/l|mmol/l|meq/l|g/dl|u/l|iu/l|mm hg|mmhg|bpm|breaths/min|°c|°f|kg|lbs|cm|mm|ml|l|%)\s*$"
    text = re.sub(units_pattern, "", text, flags=re.IGNORECASE).strip()

    # Try to canonicalize dates (various formats → YYYY-MM-DD)
    date_formats = [
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
        "%m/%d/%Y",
        "%d/%m/%Y",
        "%B %d, %Y",
        "%b %d, %Y",
    ]
    for fmt in date_formats:
        try:
            dt = datetime.strptime(text.strip(), fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            pass

    # Try to round numeric values to 1 decimal place
    try:
        num = float(text.replace(",", ""))
        # Keep as integer if it's a whole number
        if num == int(num):
            return str(int(num))
        return f"{num:.1f}"
    except ValueError:
        pass

    # Normalize yes/no synonyms
    yes_synonyms = {"yes", "true", "correct", "positive", "1"}
    no_synonyms = {"no", "false", "incorrect", "negative", "0"}
    if text in yes_synonyms:
        return "yes"
    if text in no_synonyms:
        return "no"

    return text


# ─── Metrics ────────────────────────────────────────────────────────────────

def retrieval_precision(predicted_ids: list, true_ids: list) -> float:
    """
    Fraction of predicted resource IDs that are in the ground truth.
    Returns 1.0 if both sets are empty.
    """
    predicted = set(predicted_ids or [])
    truth = set(true_ids or [])

    if not predicted and not truth:
        return 1.0
    if not predicted:
        return 0.0
    return len(predicted & truth) / len(predicted)


def retrieval_recall(predicted_ids: list, true_ids: list) -> float:
    """
    Fraction of ground truth resource IDs that were retrieved.
    Returns 1.0 if both sets are empty.
    """
    predicted = set(predicted_ids or [])
    truth = set(true_ids or [])

    if not predicted and not truth:
        return 1.0
    if not truth:
        return 1.0  # No ground truth IDs required → recall is vacuously 1
    return len(predicted & truth) / len(truth)


def answer_correctness(predicted: str, ground_truth: str) -> int:
    """
    Binary exact match after normalization.
    Returns 1 if answers match, 0 otherwise.
    """
    return int(normalize(predicted) == normalize(ground_truth))


def f1_score(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_metrics(predicted_ids: list, true_ids: list, predicted_answer: str, true_answer: str) -> dict:
    """Compute all metrics for a single question and return as a dict."""
    p = retrieval_precision(predicted_ids, true_ids)
    r = retrieval_recall(predicted_ids, true_ids)
    ac = answer_correctness(predicted_answer, true_answer)
    return {
        "retrieval_precision": p,
        "retrieval_recall": r,
        "retrieval_f1": f1_score(p, r),
        "answer_correctness": ac,
    }
