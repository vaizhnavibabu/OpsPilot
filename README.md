# OpsPilot Agent Platform

OpsPilot is an agentic operations copilot for B2B SaaS support organizations. It processes incoming support tickets, automatically classifies intent and escalation risk, retrieves matching policies, drafts a policy-grounded recommendation, verifies safety using a critic, and routes the ticket to either an automated recommendation path or a human-in-the-loop (HITL) review queue.

---

## 1. System Architecture

OpsPilot is built using a custom Python state machine. It manages the lifecycle of a support ticket through structured state transitions:

```
                  Ingest Ticket Text
                          │
                          ▼
                 planning_and_tools()
         ┌────────────────┴────────────────┐
         ▼                                 ▼
   Signal Analysis                  Knowledge Retrieval
   - Predict Escalation (LR)        - Embeddings (Sentence-Transformers)
   - Predict Intent (TF-IDF + LR)   - Cosine Similarity & Cutoff (0.35)
         │                                 │
         └────────────────┬────────────────┘
                          ▼
                    create_draft()
                          │
                          ▼
                     run_critic()
             (Validates safety & citations)
                          │
                          ▼
                  apply_hitl_policy()
             ┌────────────┴────────────┐
             ▼                         ▼
        [ RECOMMEND ]          [ HITL_REQUIRED ]
     (Low risk & PASS)      (High risk OR Critic FAIL)
```

---

## 2. Quick Start & Setup

This repository is optimized for speed and reproducibility using the **`uv`** package manager. 

### 2.1 Prerequisites
* Python 3.10+
* `uv` tool (version 0.11.32+)

### 2.2 Setup Environment & Dependencies
Initialize the virtual environment and install all dependencies:
```bash
# Create virtual environment
uv venv

# Install requirements
uv pip install -r requirements.txt
```

---

## 3. Execution Pipeline

Follow this sequence of commands to execute the pipeline end-to-end:

### Step 1: Generate Synthetic Data
Populate the knowledge base (15 markdown policies), training set (116 labeled tickets), and golden/stress test sets:
```bash
.venv\Scripts\python scripts/generate_synthetic_data.py
```

### Step 2: Train the ML Models
Train the TF-IDF classifiers for escalation risk and intent category. The serialized model artifacts will be saved to the `artifacts/` directory:
```bash
# Train escalation risk classifier (Logistic Regression)
.venv\Scripts\python -m src.models.escalation

# Train intent classifier (Logistic Regression)
.venv\Scripts\python -m src.models.intent
```

### Step 3: Run the Evaluation Suite & Ablations
Execute the evaluation harness on the 30 golden cases and 8 stress cases, which automatically computes the 4 mandatory ablation studies and writes a detailed markdown report:
```bash
.venv\Scripts\python -m src.evaluvation.run_eval
```
The report is saved to [artifacts/evaluation_report.md](file:///C:/Users/dhana/Desktop/OpsPilot/artifacts/evaluation_report.md).

### Step 4: Run Unit Tests
Run the test suite using pytest to verify system functionality:
```bash
.venv\Scripts\python -m pytest
```

---

## 4. Run a Single Ticket (CLI Entrypoint)

You can score a single ticket using the main application entrypoint.

### Example 1: Low-Risk Ticket (Auto-Recommendation)
```bash
.venv\Scripts\python -m src.app.main --ticket "I forgot my password and cannot login" --ticket-id T-ACCESS-01
```
*Expected Output:* Intent `access`, Route `RECOMMEND` (automated response).

### Example 2: High-Risk Ticket (Human Gate Required)
```bash
.venv\Scripts\python -m src.app.main --ticket "I demand an immediate refund for my subscription payment!" --ticket-id T-REFUND-01
```
*Expected Output:* Intent `refund`, Route `HITL_REQUIRED`.

--- 

## 5. Configuration Settings

All decision thresholds and runtime controls are managed centrally in [src/agent/config.py](file:///C:/Users/dhana/Desktop/OpsPilot/src/agent/config.py):
* `escalation_threshold` (Default: `0.70`): The probability threshold above which a ticket is classified as high escalation risk.
* `retrieval_top_k` (Default: `3`): Number of policy documents retrieved.
* `min_retrieval_score` (Default: `0.35`): Similarity cutoff below which matching documents are discarded.
* `max_agent_steps` (Default: `5`): Safeguard step limit for state machine loops.

You can override these dynamically by setting environment variables prefixing `OPSPILOT_` (e.g. `OPSPILOT_ESCALATION_THRESHOLD=0.30`).
