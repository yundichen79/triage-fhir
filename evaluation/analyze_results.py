"""
Analyze evaluation results and produce tables + figures.

Usage:
    python evaluation/analyze_results.py results/
    python evaluation/analyze_results.py results/triage_fhir_50.json results/vanilla_llm_50.json
"""

import argparse
import glob
import json
import os
import sys

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "../results/figures")


def load_result_file(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def build_summary_row(data: dict) -> dict:
    agg = data["aggregate"]
    return {
        "System": agg["system"],
        "N": agg["n_questions"],
        "Errors": agg.get("n_errors", 0),
        "Prec": round(agg["mean_retrieval_precision"], 3),
        "Recall": round(agg["mean_retrieval_recall"], 3),
        "F1": round(agg["mean_retrieval_f1"], 3),
        "AC": round(agg["answer_correctness"], 3),
        "Avg LLM Calls": round(agg["mean_llm_calls"], 1),
        "Avg Refine Rounds": round(agg["mean_refinement_rounds"], 2),
    }


def print_main_results_table(rows: list):
    df = pd.DataFrame(rows).set_index("System")
    print("\n" + "=" * 60)
    print("TABLE 1: Main Results")
    print("=" * 60)
    print(df.to_string())
    print()


def plot_precision_recall(all_data: dict, output_dir: str):
    """Figure 1: Precision-Recall scatter for each system."""
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))

    colors = plt.cm.Set1.colors
    for i, (system_name, data) in enumerate(all_data.items()):
        results = data["results"]
        prec = [r["retrieval_precision"] for r in results]
        recall = [r["retrieval_recall"] for r in results]
        ax.scatter(recall, prec, alpha=0.5, label=system_name, color=colors[i % len(colors)], s=30)

    ax.set_xlabel("Retrieval Recall")
    ax.set_ylabel("Retrieval Precision")
    ax.set_title("Figure 1: Retrieval Precision vs Recall")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)

    path = os.path.join(output_dir, "fig1_precision_recall.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def plot_refinement_rounds(triage_data: dict, output_dir: str):
    """Figure 2: Distribution of refinement rounds for TRIAGE-FHIR."""
    os.makedirs(output_dir, exist_ok=True)
    results = triage_data.get("results", [])
    rounds = [r.get("refinement_rounds", 0) for r in results]

    fig, ax = plt.subplots(figsize=(5, 4))
    pd.Series(rounds).value_counts().sort_index().plot(kind="bar", ax=ax)
    ax.set_xlabel("Number of Refinement Rounds")
    ax.set_ylabel("Number of Questions")
    ax.set_title("Figure 2: Verification-Agent Refinement Rounds")
    ax.grid(True, axis="y", alpha=0.3)

    path = os.path.join(output_dir, "fig2_refinement_rounds.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def plot_ac_by_system(rows: list, output_dir: str):
    """Figure 3: Answer Correctness bar chart across systems."""
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(df["System"], df["AC"], color=sns.color_palette("Set2", len(df)))
    ax.set_ylabel("Answer Correctness")
    ax.set_title("Figure 3: Answer Correctness by System")
    ax.set_ylim(0, 1.0)
    ax.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=15, ha="right")

    path = os.path.join(output_dir, "fig3_answer_correctness.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Result JSON files or a directory of JSON files")
    args = parser.parse_args()

    # Collect all JSON paths; exclude .partial.json (interrupted runs)
    json_paths = []
    for p in args.paths:
        if os.path.isdir(p):
            json_paths.extend(
                f for f in glob.glob(os.path.join(p, "*.json"))
                if not f.endswith(".partial.json")
            )
        elif not p.endswith(".partial.json"):
            json_paths.append(p)
        else:
            print(f"Skipping partial result file: {p}")

    if not json_paths:
        print("No result files found.")
        sys.exit(1)

    all_data = {}
    rows = []

    for path in sorted(json_paths):
        try:
            data = load_result_file(path)
            system = data["aggregate"]["system"]
            all_data[system] = data
            rows.append(build_summary_row(data))
        except Exception as e:
            print(f"WARNING: Could not load {path}: {e}")

    if not rows:
        print("No valid result files loaded.")
        sys.exit(1)

    print_main_results_table(rows)

    os.makedirs(FIGURES_DIR, exist_ok=True)
    plot_precision_recall(all_data, FIGURES_DIR)
    plot_ac_by_system(rows, FIGURES_DIR)

    if "triage_fhir" in all_data:
        plot_refinement_rounds(all_data["triage_fhir"], FIGURES_DIR)

    print(f"\nAll figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
