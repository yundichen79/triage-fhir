# TRIAGE-FHIR

**A Tri-Agent LLM Framework for Explainable Question Answering over FHIR EHRs**

Yale CPSC 577 Final Project — Yundi Chen, Jun Ni

---

## Overview

TRIAGE-FHIR answers clinical questions about individual patients by querying a live FHIR R4
server (HAPI FHIR) and synthesizing the retrieved evidence into a natural-language answer. Every
answer is accompanied by an **audit trace** — a step-by-step derivation that cites the exact
FHIR Resource IDs used, making the reasoning fully transparent and verifiable.

The system uses **three specialized LLM agents** (all powered by `claude-haiku-4-5-20251001`) that
collaborate through a refinement loop rather than delegating everything to a single monolithic
prompt. This separation of concerns improves retrieval quality, catches errors before they reach
the reasoning step, and produces structured, citeable outputs.

This workspace uses [Synthea](https://github.com/synthetichealth/synthea)-generated synthetic
patient data instead of real clinical records, so no protected health information is ever sent
to the LLM API.

---

## Architecture

### High-Level Pipeline

```
Clinical Question + Patient ID
        │
        ▼  (Patient FHIR UUID pre-resolved by orchestrator)
┌───────────────────┐
│   Query Agent     │  (Agent 1)
│   claude-haiku    │──── FHIR Tools ────► HAPI FHIR R4 Server
│                   │◄─── Resources ──────  (localhost:8080)
└────────┬──────────┘
         │  QueryAgentResult
         │  {retrieved_resources, retrieved_resource_ids,
         │   plan_steps, retrieved_resources_summary}
         ▼
┌───────────────────┐
│ Verification Agent│  (Agent 2)
│   claude-haiku    │
└────────┬──────────┘
         │  VerificationResult {status, issues, feedback, confidence}
         │
    ┌────┴──────────────────────────────────────┐
    │ NEEDS_REFINEMENT?                          │
    │ (up to MAX_REFINEMENT_ROUNDS = 2 rounds)  │
    └────┬──────────────────────────────────────┘
         │ feedback → back to Query Agent
         │
    VALID ▼
┌───────────────────┐
│  Reasoning Agent  │  (Agent 3)
│   claude-haiku    │
└────────┬──────────┘
         │
         ▼
  Answer + Audit Trace
  (cites specific FHIR Resource IDs)
```

### Agent 1 — Query Agent (`agents/query_agent.py`)

**Role:** Convert a natural-language clinical question into a FHIR API retrieval plan and execute it.

**How it works:**
- The orchestrator pre-resolves the patient FHIR UUID once before the first query round and injects
  it into the prompt, so the Query Agent can skip `get_patient_fhir_id` and use the correct
  `Patient/<id>` reference on every search.
- Uses **Claude tool-use** in a multi-turn loop (up to `MAX_QUERY_ITERATIONS = 4` iterations) to
  call four FHIR tools:
  - `get_patient_fhir_id(subject_id)` — resolve the patient identifier to a FHIR UUID (skipped when pre-resolved).
  - `search_fhir_resource(resource_type, params)` — search by LOINC code, date range, status, etc.
  - `get_fhir_resource_by_id(resource_type, resource_id)` — fetch a single known resource.
  - `list_resource_references(resource_type, patient_fhir_id)` — summarize available resources for discovery.
- Always emits a `retrieved_resources_summary` in the final JSON block — even when all searches
  return `total=0`. This lets downstream agents distinguish a successful zero-result search from a
  retrieval failure.
- In **single-turn ablation** mode (`multi_turn=False`), the agent executes only one batch of tool
  calls before being forced to produce a final response.
- Sets an explicit error if all iterations are exhausted without producing a final JSON block.

**Final JSON block format:**
```json
{
  "plan_steps": [
    {"step": 1, "tool": "search_fhir_resource", "resource_type": "Condition",
     "params": {"clinical-status": "active"}, "purpose": "Count active conditions"}
  ],
  "retrieved_resource_ids": ["Condition/abc-123"],
  "retrieved_resources_summary": "Searched Condition?clinical-status=active → total=3",
  "retrieved_resources": [{ ...full FHIR JSON... }]
}
```

**Key files:** `agents/query_agent.py`, `prompts/query_agent_system.txt`

### Agent 2 — Verification Agent (`agents/verification_agent.py`)

**Role:** Independently validate the retrieved resources before any answer is generated.

**How it works:**
- Receives the original question and the full `QueryAgentResult`.
- Checks six dimensions without access to any external API:
  1. **Completeness** — are all necessary resource types present?
  2. **Patient specificity** — do all resources belong to the correct patient?
  3. **Temporal accuracy** — does the retrieval match the time window asked for?
  4. **Code accuracy** — were correct clinical codes used (LOINC, SNOMED/ICD-10)?
  5. **Plan-resource consistency** — do retrieved resources match what the plan intended?
  6. **Sufficiency** — was enough data retrieved to answer? A confirmed `total=0` in the
     summary is treated as **VALID** (the patient has no matching records), not as a failure.
- Returns a structured verdict:
  ```json
  {
    "status": "VALID" | "NEEDS_REFINEMENT",
    "issues": ["..."],
    "feedback": "Specific, actionable instructions for the Query Agent",
    "confidence": 0.85
  }
  ```
- Short-circuits to `NEEDS_REFINEMENT` **only** when the query result has no resource IDs,
  no summary, and no plan steps — indicating the retrieval never ran at all.
- If `NEEDS_REFINEMENT`, the feedback is passed back to the Query Agent for another round
  (up to `MAX_REFINEMENT_ROUNDS = 2`). If `VALID`, the pipeline proceeds to the Reasoning Agent.

**Key files:** `agents/verification_agent.py`, `prompts/verification_agent_system.txt`

### Agent 3 — Reasoning Agent (`agents/reasoning_agent.py`)

**Role:** Synthesize the verified evidence into a final answer with a full audit trail.

**How it works:**
- Receives the question, the verified resources, the retrieval summary, and the verification report.
- Produces a response in two mandatory sections:
  - **DERIVATION** — 3–7 reasoning steps, each citing at least one `ResourceType/id` token.
  - **ANSWER** — a single normalized value. Format rules:
    - Numbers: without units (`82.3` not `82.3 kg`)
    - Dates: `YYYY-MM-DD`
    - Counts: integer (use `0` if `total=0` confirmed in summary — never `not found` for counts)
    - Yes/no: `yes` or `no`
    - Trend: exactly `increased`, `decreased`, or `unchanged`
    - Missing data: `not found` (for observation questions when `total=0` confirmed in summary)
- Short-circuits to `not found` only when no resources, no summary, and no plan steps exist
  (retrieval completely failed before any search ran).

**Key files:** `agents/reasoning_agent.py`, `prompts/reasoning_agent_system.txt`

### Orchestrator (`agents/orchestrator.py`)

Controls the refinement loop and assembles the final `PipelineResult`:

```python
PipelineResult:
  answer                  # normalized answer string
  audit_trace             # full DERIVATION text with resource citations
  retrieved_resource_ids  # all IDs touched during final retrieval round
  refinement_rounds       # how many Query→Verify loops ran (1–2)
  total_llm_calls         # total Claude API calls made
  error                   # non-empty if pipeline failed
```

**Ablation flags** on `run_pipeline()`:
- `use_verification=False` — skip Agent 2 entirely (Ablation 1: No Verification)
- `multi_turn=False` — run Query Agent in single-turn mode (Ablation 2: Single-Turn)

### FHIR Tool Layer (`tools/`)

| File | Purpose |
|---|---|
| `fhir_client.py` | `requests`-based HTTP client for HAPI FHIR with tenacity retry (3 attempts, exponential backoff) |
| `fhir_tools.py` | Claude tool-use JSON schemas + `execute_tool()` dispatcher; normalizes `patient` params to `Patient/<id>` format; caps tool results at 20 entries to avoid token overflow |
| `fhir_resource_index.py` | Reference table of supported resource types and search parameters, injected into the Query Agent system prompt |

`FHIRClient.get_patient_fhir_id()` handles UUID-style HAPI IDs (pass-through) and numeric HAPI IDs
(pass-through), keeping the interface uniform.

### Data Layer

| Path | Contents |
|---|---|
| `data/raw/synthea-fhir/` | Synthea FHIR R4 Transaction Bundle JSON files (one per patient) |
| `data/processed/synthea_patient_ids.json` | HAPI-assigned Patient FHIR IDs, written by `import_synthea.py` |
| `data/processed/eval_questions_synthea.json` | Auto-generated Q&A benchmark with multi-difficulty questions |
| `fhir_server/docker-compose.yml` | HAPI FHIR v6 + PostgreSQL 16 |

---

## Setup

### 1. Create environment and install dependencies

```bash
conda create -n triage-fhir python=3.11 -y
conda activate triage-fhir
pip install -r requirements.txt
```

### 2. Set environment variables

```bash
cp .env.example .env
# Edit .env and set: ANTHROPIC_API_KEY=sk-ant-...
```

### 3. Start the FHIR server

```bash
cd fhir_server
docker compose up -d
```

Wait ~60 seconds for HAPI FHIR to start, then verify:

```bash
curl http://localhost:8080/fhir/metadata | python -m json.tool | head -20
```

### 4. Generate Synthea synthetic patient data

```bash
# Download Synthea
curl -LO https://github.com/synthetichealth/synthea/releases/latest/download/synthea-with-dependencies.jar

# Generate 100 synthetic patients (FHIR R4 bundles)
java -jar synthea-with-dependencies.jar -p 100 \
  --exporter.fhir.export=true \
  --exporter.baseDirectory=./synthea_output

# Copy output into the project
cp synthea_output/fhir/*.json data/raw/synthea-fhir/
```

> **Note on HAPI-1091 errors:** Synthea embeds raw `http://` URLs in conditional references
> (e.g. `Practitioner?identifier=http://hl7.org/...`). The import script percent-encodes these
> automatically. It also loads `hospitalInformation*.json` and `practitionerInformation*.json`
> first so that Practitioner/Organization/Location resources exist before patient bundles reference them.

### 5. Import data into HAPI FHIR

```bash
python fhir_server/import_synthea.py
```

POSTs each Synthea Bundle to HAPI FHIR (shared resources first, then patient bundles) and saves
patient IDs to `data/processed/synthea_patient_ids.json`. Then verify:

```bash
python fhir_server/verify_synthea_import.py
```

### 6. Generate the evaluation dataset

```bash
python evaluation/generate_synthea_eval.py
```

Creates `data/processed/eval_questions_synthea.json`. See **Evaluation Dataset** section below
for a description of question types and ground-truth conventions.

---

## Quick Test

```bash
python -c "
from agents.orchestrator import run_pipeline
PATIENT_ID = 'paste-id-here'
result = run_pipeline(
    f'What is the birth date of patient {PATIENT_ID}?',
    {'subject_id': PATIENT_ID}
)
print('Answer:', result.answer)
print('Audit trace:', result.audit_trace)
print('Resource IDs used:', result.retrieved_resource_ids)
print('Refinement rounds:', result.refinement_rounds)
print('Total LLM calls:', result.total_llm_calls)
"
```

---

## Running Evaluation

Add `--delay 30` between questions to stay within API rate limits (30k tokens/min).
Add `--initial-delay 60` if running back-to-back after a previous system.

```bash
# Full TRIAGE-FHIR system
python evaluation/run_eval.py --system triage_fhir --n 50 \
  --data data/processed/eval_questions_synthea.json --delay 30

# Baselines
python evaluation/run_eval.py --system single_agent --n 50 \
  --data data/processed/eval_questions_synthea.json --delay 30
python evaluation/run_eval.py --system vanilla_llm --n 50 \
  --data data/processed/eval_questions_synthea.json --delay 5

# Ablations
python evaluation/run_eval.py --system no_verification --n 50 \
  --data data/processed/eval_questions_synthea.json --delay 30
python evaluation/run_eval.py --system single_turn --n 50 \
  --data data/processed/eval_questions_synthea.json --delay 30

# Analyze and compare all results
python evaluation/analyze_results.py results/
```

---

## Evaluation Dataset

`evaluation/generate_synthea_eval.py` queries the live FHIR server and derives Q&A pairs with
provably correct ground-truth answers and resource IDs. Questions span three difficulty levels:

| Prefix | Question | Difficulty | Notes |
|---|---|---|---|
| `demo` | What is the birth date of patient X? | Easy | Single Patient field |
| `dgender` | What is the gender of patient X? | Easy | Single Patient field |
| `dact_cond` | How many **active** conditions does patient X have? | Medium | Requires `clinical-status=active` filter; answer is `0` if none |
| `denc_year` | How many encounters did patient X have in {YYYY}? | Medium | Requires date-range params; year embedded in question |
| `dact_med` | How many **active** medication requests does patient X have? | Medium | Requires `status=active` filter; answer is `0` if none |
| `dwt` | Most recent body weight (kg) | Medium | LOINC 29463-7, `_sort=-date&_count=1` |
| `dbmi` | Most recent BMI | Medium | LOINC 39156-5 |
| `dhr` | Most recent heart rate (beats/min) | Medium | LOINC 8867-4 |
| `dsbp` | Most recent systolic blood pressure (mmHg) | Hard | BP panel LOINC 55284-4; value lives in `component[].valueQuantity` where `component.code=8480-6` |
| `dhba1c` | Most recent hemoglobin A1c (%) | Hard | LOINC 4548-4; only diabetic/at-risk patients have records |
| `dwt_trend` | Did weight increase or decreased from first to most recent? | Hard | Requires two queries (`_sort=date` and `_sort=-date`); comparison; answer is `increased`/`decreased`/`unchanged` |
| `dwt_count` | How many body weight observations are recorded? | Hard | Must read `bundle.total`, not count returned entries |

**Ground-truth conventions:**
- Count questions return `"0"` when no matching resources exist (not `"not found"`).
- Observation questions return `"not found"` when no observation of that type exists for the patient.
- Trend questions (`dwt_trend`) are skipped for patients with fewer than 2 weight observations
  (the question is ill-posed, not a "not found" case).
- Encounter-year questions (`denc_year`) are skipped when no suitable year can be selected.

---

## Evaluation Metrics

| Metric | Formula | Notes |
|---|---|---|
| Retrieval Precision | \|predicted ∩ truth\| / \|predicted\| | Penalizes retrieving irrelevant resources |
| Retrieval Recall | \|predicted ∩ truth\| / \|truth\| | Penalizes missing required resources |
| Retrieval F1 | Harmonic mean of P and R | Overall retrieval quality |
| Answer Correctness | Binary exact match after normalization | Normalized: units stripped, dates → YYYY-MM-DD, numbers → 1 decimal |

**Normalization details (`evaluation/metrics.py`):**
- "Not found" synonyms (`"insufficient data"`, `"no data"`, `"not available"`, `"unknown"`, `"none"`, etc.)
  all normalize to `"not found"` for comparison against ground-truth.
- Numbers are rounded to 1 decimal; whole numbers are returned as integers (`"5.0"` → `"5"`).
- Dates in any common format are canonicalized to `YYYY-MM-DD`.

**Error handling in aggregates:**
- Questions that error (API failure, timeout after retries) always receive metrics of 0.0 — they
  are not excluded from the aggregate, so error-prone systems are correctly penalized.
- `.partial.json` files (from Ctrl+C interrupted runs) are excluded from `analyze_results.py`.

Ground-truth resource IDs come from `eval_questions_synthea.json`, derived programmatically from
the FHIR server at dataset generation time. For count and "not found" questions, the ground-truth
ID list is empty (no specific resource body is required to answer).

---

## Ablation Studies

| System | `use_verification` | `multi_turn` | Description |
|---|---|---|---|
| **TRIAGE-FHIR** | True | True | Full three-agent system |
| No Verification | False | True | Ablation 1: remove Verification Agent |
| Single-Turn | True | False | Ablation 2: Query Agent makes one batch of tool calls instead of iterating |
| Single-Agent | — | — | Baseline: one Claude agent handles retrieval and reasoning in one session |
| Vanilla LLM | — | — | Baseline: zero-shot Claude with no FHIR access |

---

## Project Structure

```
triage-fhir/
├── config.py                        # API keys, model name, loop limits
├── requirements.txt
├── .env.example                     # Copy to .env and fill in ANTHROPIC_API_KEY
├── data/
│   ├── raw/synthea-fhir/            # Synthea FHIR R4 Bundle JSON files (one per patient)
│   └── processed/
│       ├── synthea_patient_ids.json # HAPI-assigned patient IDs (written by import_synthea.py)
│       └── eval_questions_synthea.json  # Generated Q&A benchmark
├── fhir_server/
│   ├── docker-compose.yml           # HAPI FHIR v6 + PostgreSQL 16
│   ├── import_synthea.py            # Bulk-import Synthea bundles (shared resources first)
│   └── verify_synthea_import.py     # Sanity-check resource counts
├── tools/
│   ├── fhir_client.py               # HAPI FHIR REST client (tenacity retry, 3 attempts)
│   ├── fhir_tools.py                # Claude tool schemas + dispatcher (patient param normalization)
│   └── fhir_resource_index.py       # Supported resource types + search params (injected into prompt)
├── agents/
│   ├── orchestrator.py              # Pipeline controller: pre-resolves patient UUID, runs refinement loop
│   ├── query_agent.py               # Agent 1: multi-turn FHIR retrieval + backfill + loop exhaustion detection
│   ├── verification_agent.py        # Agent 2: resource validation (smart zero-result shortcut)
│   └── reasoning_agent.py           # Agent 3: answer synthesis (distinguishes "0" count from "not found")
├── prompts/
│   ├── query_agent_system.txt       # Instructs model to always write summary, even for total=0
│   ├── verification_agent_system.txt # total=0 confirmed in summary is VALID, not a sufficiency issue
│   └── reasoning_agent_system.txt   # "How many" + total=0 → "0"; "What was" + total=0 → "not found"
├── baselines/
│   ├── single_agent.py              # One-agent baseline (Claude + FHIR tools, full format rules)
│   └── vanilla_llm.py               # Zero-shot Claude baseline (no FHIR access)
├── evaluation/
│   ├── generate_synthea_eval.py     # Auto-generate Q&A: 12 templates, 3 difficulty levels
│   ├── run_eval.py                  # Batch runner: per-question metrics, error rows always score 0
│   ├── metrics.py                   # Precision, recall, F1, answer correctness + not-found normalization
│   └── analyze_results.py           # Cross-system comparison + figures (skips .partial.json)
└── results/                         # Evaluation JSON outputs + figures/
```
