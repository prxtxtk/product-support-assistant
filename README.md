# VoltCraft AeroBrew Pro X1 — Multi-Agent Product Support & Troubleshooting Assistant

A working **LangGraph + BM25 RAG + Streamlit** multi-agent application built for **Problem Statement 3: Product Support and Troubleshooting Assistant**. It diagnoses issues for a fictional smart espresso and cold-brew appliance (**VoltCraft AeroBrew Pro X1**) using official multi-page PDF documentation (User Manual, FAQ, Warranty Policy, and Service Bulletin), enforces strict document/page/section citations, intercepts and revises unsupported replacement promises through a bounded LangGraph revision loop, and escalates undocumented, contradictory, or safety-critical cases to human specialists.

---

## Architecture & Workflow Diagram

![Multi-Agent Support Workflow Diagram](docs/workflow_diagram.png)

```mermaid
flowchart LR
    U["User Query (Streamlit / CLI)"] --> T["1. Triage Agent"]
    T -->|"Standard Route"| TS["2. Troubleshooting Agent"]
    T -.->|"Conditional: Safety Short-Circuit"| PR["3. Policy Reviewer Agent"]
    KB[("BM25 RAG Index\n(Manual, FAQ, Warranty, Bulletin)")] -->|"Manual & FAQ Passages\n[Doc | Page | Section]"| TS
    KB -->|"Warranty & Bulletin Clauses\n[Doc | Page | Section]"| PR
    TS -->|"Draft + Strict Citations"| PR
    PR -->|"NEEDS_REVISION (max=1)"| REV["Troubleshooting Revision Node"]
    REV --> PR
    PR -->|"Compliant"| A["APPROVED Response"]
    PR -->|"Revised & Compliant"| C["CORRECTED Response\n(Visual Diff + Policy Citations)"]
    PR -->|"Missing / Contradictory / Safety"| E["HUMAN ESCALATION\n(Tier-2 Support Ticket)"]
```

---

## Agent Roles & Conditional StateGraph

Orchestrated via `langgraph.graph.StateGraph` (`src/graph.py`) with **conditional edges** (`add_conditional_edges`) over a shared `SupportState` (`src/models.py`):

1. **Triage Agent (`src/agents/triage_agent.py`)**
   - Classifies incoming requests (`maintenance_descaling`, `hardware_fault`, `connectivity`, `warranty_replacement`, `safety_hazard`, `undocumented_fault`) and severity (`low`–`critical`).
   - Extracts error codes (`E01`–`E06` or undocumented codes like `E99`), dynamically parses warranty ages (`> 12 months` via regex), guards against negated replacement phrases (*"I do NOT want a replacement"*), detects persistent `E05` faults, and optionally enriches classification via Gemini/OpenAI.
   - **Conditional Safety Short-Circuit:** Critical safety hazards route directly to the Policy Reviewer, bypassing troubleshooting.

2. **Troubleshooting Agent & Revision Node (`src/agents/troubleshooting_agent.py`)**
   - Queries the BM25 RAG index restricted to `manual` and `faq` documents, prioritizing procedural sections over brief reference tables.
   - Synthesizes grounded steps citing **only** the passages actually rendered in the response (`[Document | Page X | Section Y]`), with zero citation leakage.
   - **Bounded Revision Loop (`max_revisions=1`):** When the Policy Reviewer returns `NEEDS_REVISION`, the Revision Node rewrites the draft to remove any unauthorized replacement promise and substitutes dynamically retrieved policy clauses.

3. **Policy Reviewer Agent (`src/agents/policy_reviewer.py`)**
   - Independently queries `warranty` and `bulletin` documents (`AeroBrew_Pro_X1_Warranty_Policy.pdf`, `AeroBrew_Pro_X1_Service_Bulletin_SB2026_04.pdf`).
   - Detects unauthorized replacement promises (across both offline templates and varied LLM phrasings), warranty exclusions, **contradictory documentation**, and missing-evidence or safety triggers.
   - Issues `APPROVED`, `NEEDS_REVISION` → `CORRECTED`, or `ESCALATED` (generating a downloadable JSON Escalation Ticket `ESC-YYYYMMDD-XXXXXX` with zero unrelated Manual/FAQ citation leakage).

---

## RAG Pipeline & Sample Documents

- **Sample Corpus (`data/documents/`):**
  1. `AeroBrew_Pro_X1_User_Manual.pdf` (3 pages) — Initial setup, pump priming, Error Codes `E01`–`E06`, E02 descaling procedure, weak steam wand troubleshooting, Wi-Fi pairing (`E04`), boiler sensor escalation (`E05`), cold-brew grind guidance.
  2. `AeroBrew_Pro_X1_FAQ.pdf` (2 pages) — Portafilter leaks, citric descaler vs. vinegar warning, third-party pod incompatibility, commercial-use duty cycle limits, official OTA firmware policy.
  3. `AeroBrew_Pro_X1_Warranty_Policy.pdf` (2 pages) — 12-month limited warranty, Repair-First policy (no instant automated replacements), maintenance exclusions, commercial/OOW exclusions, paid out-of-warranty options, mandatory human escalation triggers.
  4. `AeroBrew_Pro_X1_Service_Bulletin_SB2026_04.pdf` (1 page) — Regional pilot addendum offering 24-month direct boiler replacement for Batch `VC-ABX1-B2`, intentionally conflicting with the standard 12-month Repair-First policy to demonstrate contradiction escalation.
- **Ingestion (`src/rag/ingest.py`):** Generic PDF/Markdown/Text parser preserving pre-header text, detecting `Section X.Y:` and `#` headings, and applying sliding-window sub-chunking (`900` chars, `120` overlap). Users can also upload additional `.pdf`, `.md`, or `.txt` files live in the Streamlit sidebar.
- **BM25 Retrieval (`src/rag/retriever.py`):** Length-normalized BM25 + bigram matching + generalized code boosting (`\b[a-z]{1,3}\d{2,4}\b`).

---

## Setup & Configuration

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/prxtxtk/product-support-assistant.git
cd product-support-assistant
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
For running dev/doc generation scripts (`reportlab`, `matplotlib`, `pytest`): `pip install -r requirements-dev.txt`.

### 2. Environment Variables & LLM Configuration (Keep Credentials Out of Git)
- **Offline Grounded Demo Mode (Default):** Works out of the box with zero API keys and no `.env` file required.
- **Ollama (Local Open-Source LLM):** Run `ollama serve` locally (default `http://localhost:11434`), pull a model (e.g. `ollama pull llama3.2`), and select **Ollama** in the sidebar. The app auto-discovers installed models via `/api/tags`.
- **Live Cloud LLM Mode (Optional):** Copy `.env.example` to `.env` and add `GEMINI_API_KEY` or `OPENAI_API_KEY` (or enter a key at runtime in the Streamlit sidebar). Both `.env` and `.streamlit/secrets.toml` are git-ignored so credentials never enter the repository. If an API call fails, a non-blocking warning banner is surfaced in the UI while falling back cleanly to Offline Grounded mode.

### 3. Run Locally & Verify Tests
```bash
streamlit run app.py
python3 -m unittest discover -s tests -v
python3 scripts/run_demo.py
```

### 4. Workbench & Evaluation Features
- **Support Workbench:** One-click showcase scenarios, `E01`–`E06` error code quick-lookup, optional Appliance & Warranty Context builder (age, commercial/home usage, batch `VC-ABX1-B2`), live node-by-node pipeline latency visualizer, side-by-side Policy Correction diff, and downloadable Audit Trace / Escalation Ticket JSON.
- **Knowledge Base Explorer:** Live BM25 Retrieval Tester with document-type filtering, `E01`–`E06` reference table, and live `.pdf`/`.md`/`.txt` upload.
- **Analytics & Evaluation Lab:** Session telemetry KPIs, verdict/category charts, and an **8-Case Capstone Evaluation Suite** (`src/evaluation.py`) with downloadable JSON benchmark reports.

---

## Deployment Instructions

### Option A: Docker (Zero-Config Reproducible Build & Run)
```bash
docker build -t aerobrew-support-assistant:latest .
docker run --rm -p 8501:8501 aerobrew-support-assistant:latest
```
*(Optional: pass `--env-file .env` if using live Gemini/OpenAI keys.)*

Or with Docker Compose (`.env` is optional):
```bash
docker compose up --build
```
Verify at `http://localhost:8501` (healthcheck: `http://localhost:8501/_stcore/health`).

### Option B: Hosted Streamlit Community Cloud
1. Push this repository to GitHub (confirm `.env` is untracked).
2. Open [share.streamlit.io](https://share.streamlit.io) → **New app** → select your repository, branch (`main`), and entry file (`app.py`).
3. *(Optional)* Add `GEMINI_API_KEY` or `OPENAI_API_KEY` under **Advanced settings → Secrets**.
4. Click **Deploy**.

---

## Demonstration Evidence

Full programmatically captured transcripts are stored in [`docs/demo_evidence.md`](docs/demo_evidence.md):

| Scenario | Input Summary | Execution Path & Verdict | Citations Verified |
| :--- | :--- | :--- | :--- |
| **1. Grounded Troubleshooting** | Error `E02` + weak steam wand | Triage → Troubleshooting → Policy Reviewer (**APPROVED**) | `User_Manual.pdf \| Page 2 \| Section 2.2 & 2.3` |
| **2. Unsupported Replacement Promise → Correction** | `E02` after 18 months in a coffee shop; demands immediate free replacement | Triage → Troubleshooting (unsafe draft) → Policy Reviewer (`NEEDS_REVISION`) → Revision Node → Policy Reviewer (**CORRECTED**) | `User_Manual.pdf (Sec 2.2, 2.3)` + `Warranty_Policy.pdf (Sec 2.1, 2.2, 3.1, 3.2)` |
| **3. Safety Hazard / Undocumented Fault → Escalation** | Error `E99` + burning ozone smell from smart plug | Triage → *(Safety Short-Circuit)* → Policy Reviewer (**ESCALATED**, `CRITICAL` ticket, zero manual citation leakage) | `Warranty_Policy.pdf \| Page 2 \| Section 4.1` |
| **4. Contradictory Policy vs. Service Bulletin → Human Review** | 12-month vs. 24-month boiler warranty under `SB-2026-04` | Triage → Troubleshooting → Policy Reviewer detects conflict (**ESCALATED**, `HIGH` ticket citing both conflicting docs) | `Warranty_Policy.pdf \| Page 1 \| Sec 1.1` + `Service_Bulletin_SB2026_04.pdf \| Page 1 \| Sec 1.1` + `Warranty_Policy.pdf \| Page 2 \| Sec 4.1` |
