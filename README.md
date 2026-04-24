# TRIAGE-FHIR

**A Tri-Agent LLM Framework for Explainable Question Answering over FHIR EHRs**

Yale CPSC 5770 Final Project — Yundi Chen, Jun Ni

---

## Overview

TRIAGE-FHIR answers clinical questions about individual patients by querying a live FHIR R4
server (HAPI FHIR) and synthesizing the retrieved evidence into a natural-language answer. Every
answer is accompanied by an **audit trace** — a step-by-step derivation that cites the exact
FHIR Resource IDs used, making the reasoning fully transparent and verifiable.

The system uses **three specialized LLM agents** (all powered by Claude claude-sonnet-4-6) that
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
        ▼
┌───────────────────┐
│   Query Agent     │  (Agent 1)
│   claude-sonnet   │──── FHIR Tools ────► HAPI FHIR R4 Server
│                   │◄─── Resources ──────  (localhost:8080)
└────────┬──────────┘
         │  QueryAgentResult
         │  {retrieved_resources, retrieved_resource_ids, plan_steps}
         ▼
┌───────────────────┐
│ Verification Agent│  (Agent 2)
│   claude-sonnet   │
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
│   claude-sonnet   │
└────────┬──────────┘
         │
         ▼
  Answer + Audit Trace
  (cites specific FHIR Resource IDs)
```

### Agent 1 — Query Agent (`agents/query_agent.py`)

**Role:** Convert a natural-language clinical question into a FHIR API retrieval plan and execute it.

**How it works:**
- Receives the question, patient ID, and optional refinement feedback from a prior round.
- Uses **Claude tool-use** in a multi-turn loop (up to `MAX_QUERY_ITERATIONS = 4` iterations) to
  call four FHIR tools:
  - `get_patient_fhir_id(subject_id)` — resolve the patient identifier to a FHIR UUID.
  - `search_fhir_resource(resource_type, params)` — search by LOINC code, date range, status, etc.
  - `get_fhir_resource_by_id(resource_type, resource_id)` — fetch a single known resource.
  - `list_resource_references(resource_type, patient_fhir_id)` — summarize available resources for discovery.
- Continues calling tools until it has enough data, then emits a structured JSON block:
  ```json
  {
    "plan_steps": ["Step 1: resolve patient ID", "Step 2: search Observation..."],
    "retrieved_resource_ids": ["Patient/abc", "Observation/xyz"],
    "retrieved_resources": [{ ...full FHIR JSON... }]
  }
  ```
- In **single-turn ablation** mode (`multi_turn=False`), the agent executes only one batch of tool
  calls before being forced to produce a final response.

**Key files:** `agents/query_agent.py`, `prompts/query_agent_system.txt`

### Agent 2 — Verification Agent (`agents/verification_agent.py`)

**Role:** Independently validate the retrieved resources before any answer is generated.

**How it works:**
- Receives the original question and the full `QueryAgentResult`.
- Checks five dimensions without access to any external API — reasoning only over the retrieved data:
  1. **Completeness** — are all necessary resource types present? (e.g., does a lab question have Observations?)
  2. **Patient specificity** — do all resources belong to the correct patient?
  3. **Temporal accuracy** — if the question asks for "most recent" or a date range, is that reflected?
  4. **Code accuracy** — were the correct clinical codes used? (LOINC for labs, SNOMED/ICD-10 for conditions)
  5. **Sufficiency** — is there enough data to actually answer the question?
- Returns a structured verdict:
  ```json
  {
    "status": "VALID" | "NEEDS_REFINEMENT",
    "issues": ["Missing Observation for glucose (LOINC 2345-7)"],
    "feedback": "Re-search Observation with code=2345-7 and _sort=-date",
    "confidence": 0.85
  }
  ```
- If `NEEDS_REFINEMENT`, the feedback is passed back to the Query Agent for another round
  (up to `MAX_REFINEMENT_ROUNDS = 2`). If `VALID`, the pipeline proceeds to the Reasoning Agent.
- Special case: if the Query Agent returned zero resources, Verification immediately returns
  `NEEDS_REFINEMENT` without calling the LLM.

**Key files:** `agents/verification_agent.py`, `prompts/verification_agent_system.txt`

### Agent 3 — Reasoning Agent (`agents/reasoning_agent.py`)

**Role:** Synthesize the verified evidence into a final answer with a full audit trail.

**How it works:**
- Receives the question, the verified resources, and the verification report.
- Produces a response in two mandatory sections:
  - **DERIVATION** — 3–7 reasoning steps, each citing at least one `ResourceType/id` token.
  - **ANSWER** — a single normalized line (number without units, date as YYYY-MM-DD,
    yes/no lowercase, comma-separated list).
- Example output:
  ```
  DERIVATION:
  1. Retrieved Patient/178186 to confirm patient identity.
  2. Searched Observation with LOINC 29463-7 (body weight); most recent entry
     is Observation/201045 dated 2023-08-14 with value 82.3 kg.
  3. Converting to the requested unit: 82.3 kg.

  ANSWER: 82.3
  ```
- The cited resource IDs are extracted via regex and stored as `cited_resource_ids` in the
  pipeline result, enabling retrieval precision/recall evaluation.

**Key files:** `agents/reasoning_agent.py`, `prompts/reasoning_agent_system.txt`

### Orchestrator (`agents/orchestrator.py`)

Controls the refinement loop and assembles the final `PipelineResult`:

```python
PipelineResult:
  answer                  # normalized answer string
  audit_trace             # full DERIVATION text with resource citations
  retrieved_resource_ids  # all IDs touched during retrieval
  refinement_rounds       # how many Query→Verify loops ran (0–2)
  total_llm_calls         # total Claude API calls made
  error                   # non-empty if pipeline failed
```

**Ablation flags** on `run_pipeline()`:
- `use_verification=False` — skip Agent 2 entirely (Ablation 1: No Verification)
- `multi_turn=False` — run Query Agent in single-turn mode (Ablation 2: Single-Turn)

### FHIR Tool Layer (`tools/`)

All three agents share the same FHIR client:

| File | Purpose |
|---|---|
| `fhir_client.py` | `requests`-based HTTP client for HAPI FHIR with retry (tenacity, 3 attempts) |
| `fhir_tools.py` | Claude tool-use JSON schemas + `execute_tool()` dispatcher |
| `fhir_resource_index.py` | Reference table of supported resource types and their search parameters, injected into the Query Agent system prompt |

`FHIRClient.get_patient_fhir_id()` handles both UUID-style HAPI IDs (passed through directly)
and numeric HAPI IDs (also passed through), keeping the interface uniform across patient types.

### Data Layer

| Path | Contents |
|---|---|
| `data/raw/synthea-fhir/` | Synthea FHIR R4 Transaction Bundle JSON files (one per patient) |
| `data/processed/synthea_patient_ids.json` | HAPI-assigned Patient FHIR IDs, written by `import_synthea.py` |
| `data/processed/eval_questions_synthea.json` | Auto-generated Q&A benchmark (birth date, gender, counts, vitals) |
| `fhir_server/docker-compose.yml` | HAPI FHIR v6 + PostgreSQL 16 |

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set environment variables

```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY and OPENAI_API_KEY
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

### 5. Import data into HAPI FHIR

```bash
python fhir_server/import_synthea.py
```

POSTs each Synthea Bundle to HAPI FHIR and saves patient IDs to
`data/processed/synthea_patient_ids.json`. Then verify:

```bash
python fhir_server/verify_synthea_import.py
```

### 6. Generate the evaluation dataset

```bash
python evaluation/generate_synthea_eval.py
```

Creates `data/processed/eval_questions_synthea.json` with auto-derived Q&A pairs
(birth date, gender, condition counts, observations, etc.) with provably correct answers
derived directly from the FHIR data — no external benchmark CSV needed.

---

## Quick Test

Pick any Patient ID from `verify_synthea_import.py` output, then:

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
python evaluation/analyze_results.py results/*.json
```

---

## Evaluation Metrics

| Metric | Formula | Notes |
|---|---|---|
| Retrieval Precision | \|predicted ∩ truth\| / \|predicted\| | Are retrieved resources relevant? |
| Retrieval Recall | \|predicted ∩ truth\| / \|truth\| | Were all needed resources retrieved? |
| Retrieval F1 | Harmonic mean of P and R | Overall retrieval quality |
| Answer Correctness | Binary exact match | After normalization (units stripped, dates → YYYY-MM-DD, numbers rounded to 1 decimal) |

Ground-truth resource IDs come from `eval_questions_synthea.json`, which records which FHIR
resources were accessed when deriving the correct answer programmatically.

---

## Ablation Studies

| System | `use_verification` | `multi_turn` | Description |
|---|---|---|---|
| **TRIAGE-FHIR** | True | True | Full three-agent system |
| No Verification | False | True | Ablation 1: remove Verification Agent |
| Single-Turn | True | False | Ablation 2: Query Agent makes one batch of tool calls instead of iterating |
| Single-Agent | — | — | Baseline: one Claude agent handles retrieval and reasoning in one session |
| Vanilla LLM | — | — | Baseline: zero-shot GPT-4o, no FHIR access |

---

## Project Structure

```
triage-fhir-synthea/
├── config.py                        # API keys, model names, loop limits
├── requirements.txt
├── data/
│   ├── raw/synthea-fhir/            # Synthea FHIR R4 Bundle JSON files
│   └── processed/
│       ├── synthea_patient_ids.json # HAPI-assigned patient IDs
│       └── eval_questions_synthea.json
├── fhir_server/
│   ├── docker-compose.yml           # HAPI FHIR v6 + PostgreSQL 16
│   ├── import_synthea.py            # Bulk-import Synthea bundles
│   └── verify_synthea_import.py     # Sanity-check resource counts
├── tools/
│   ├── fhir_client.py               # HAPI FHIR REST client (tenacity retry)
│   ├── fhir_tools.py                # Claude tool schemas + dispatcher
│   └── fhir_resource_index.py       # Supported resource types + search params
├── agents/
│   ├── orchestrator.py              # Pipeline controller + refinement loop
│   ├── query_agent.py               # Agent 1: multi-turn FHIR retrieval
│   ├── verification_agent.py        # Agent 2: resource validation
│   └── reasoning_agent.py           # Agent 3: answer synthesis + audit trace
├── prompts/
│   ├── query_agent_system.txt
│   ├── verification_agent_system.txt
│   └── reasoning_agent_system.txt
├── baselines/
│   ├── single_agent.py              # One-agent baseline (Claude + FHIR tools)
│   └── vanilla_llm.py               # Zero-shot GPT-4o baseline
├── evaluation/
│   ├── generate_synthea_eval.py     # Auto-generate Q&A from FHIR data
│   ├── run_eval.py                  # Batch evaluation runner
│   ├── metrics.py                   # Precision, recall, F1, answer correctness
│   └── analyze_results.py           # Cross-system comparison + figures
└── results/                         # Evaluation JSON outputs + figures
```
