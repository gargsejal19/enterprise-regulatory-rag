# Enterprise Regulatory Compliance RAG API (P1)

A production-grade, observable, and security-hardened **Retrieval-Augmented Generation (RAG)** microservice built with **FastAPI**, **Google Gemini**, **Hybrid Search (Vector + Keyword RRF)**, **4-Layer Security Guardrails**, and **Langfuse** tracing.

Designed for financial-services compliance workflows where **zero hallucinations**, **strict citation verification**, **PII data privacy**, and **auditability** are mandatory.

---

## System Architecture

```mermaid
flowchart TD
    Client["Client / Swagger UI / API Caller"] -->|POST /ask or /ask/stream| FastAPI["FastAPI + Uvicorn (Async REST + SSE)"]

    subgraph Guardrails_In ["1. Input & Privacy Guardrails (guardrails.py)"]
        InjCheck["Direct Prompt Injection Detector"]
        PIIVault["Reversible PII Vault (Masking in RAM)"]
    end

    FastAPI --> InjCheck
    InjCheck -->|Attack Detected| Block1["Refuse ($0 LLM Cost)"]
    InjCheck -->|Clean| PIIVault

    PIIVault -->|Masked Query & History| Rewriter["Query Rewriter (Gemini Flash-Lite)"]
    Rewriter -->|Standalone Query| HybridRetriever

    subgraph Retrieval ["2. Hybrid Retrieval & Pre-LLM Gate"]
        HybridRetriever["Hybrid Search: Cosine Vector + Keyword RRF"]
        MetaFilter["Metadata Pre-Filter (status=ACTIVE, region)"]
        SimGate{"Max Vector Score >= Threshold?"}
    end

    MetaFilter --- HybridRetriever
    HybridRetriever --> SimGate
    SimGate -->|Below Threshold| Block2["Gate Blocked ($0 Generation Cost)"]
    SimGate -->|Pass| ContextSanitizer

    subgraph Generation ["3. Grounded Generation & Output Rails"]
        ContextSanitizer["PDF Chunk Sanitizer + XML Delimiters"]
        GeminiGen["Gemini Structured Output (temperature=0.0, Pydantic)"]
        CiteCheck["Citation Whitelist & Secret Leak Validator"]
        PIIRestore["PII Vault Restoration (Final Response Only)"]
    end

    ContextSanitizer --> GeminiGen
    GeminiGen --> CiteCheck
    CiteCheck --> PIIRestore
    PIIRestore -->|Verified JSON + Citations| Client

    FastAPI -.->|Async OpenTelemetry Spans & Cost| Langfuse[("Self-Hosted Langfuse (Docker)")]
    Rewriter -.-> Langfuse
    HybridRetriever -.-> Langfuse
    GeminiGen -.-> Langfuse
```

---

## Key Engineering Highlights

* **Hybrid Search with Reciprocal Rank Fusion (RRF):** Combines dense semantic embeddings (`gemini-embedding-001`) with lexical keyword overlap and strict metadata pre-filtering (`status == "ACTIVE"`, `region`) so superseded policies never leak into answers.
* **4-Layer Defense-in-Depth Guardrails (`guardrails.py`):**
  1. **Direct Injection Blocker:** Blocks jailbreak/override attempts prior to embedding or LLM spend.
  2. **Reversible PII Vault:** Masks sensitive identifiers (`EMAIL`, `PHONE`, `PAN_ID`, `CARD_OR_SSN`) locally in RAM before calling external LLM APIs or writing telemetry logs, restoring values only in the final response.
  3. **Indirect Document Sanitizer:** Strips embedded directives and markdown image exfiltration links (`![...](http...)`) from retrieved PDFs and isolates chunks inside `<untrusted_document_context>` delimiters.
  4. **Deterministic Citation & Leak Verification:** Enforces Pydantic JSON schemas at `temperature=0.0`, filters out any `chunk_id` not present in the retrieved top-4 whitelist, and blocks accidental secret/delimiter leaks.
* **End-to-End Observability (Langfuse):** Self-hosted Langfuse stack capturing hierarchical trace trees, retrieval scores, input/output token counts, and per-request USD cost with zero PII logged.
* **Automated CI/CD Regression Gate:** GitHub Actions (`.github/workflows/eval_ci.yml`) runs guardrail unit assertions and retrieval evaluation on every Pull Request, failing the build if `Recall@4` or guardrail checks drop.

---

## Evaluation & Ablation Results

Evaluated against **`golden_dataset_50.json`** (36 answerable regulatory queries + 14 out-of-scope queries) via `eval_report_generator.py`:

### 1. Retrieval Ablation: Vector-Only vs. Hybrid RRF
| Metric | Vector-Only (Baseline) | Hybrid RRF + Reranker | Delta |
| :--- | :---: | :---: | :---: |
| **Recall@4** | 100.00% | **97.22%** | **-2.78%** |
| **MRR@4** | 0.931 | **0.824** | **-0.106** |
| **p95 Retrieval Latency** | — | **3970.7 ms** | — |

### 2. Guardrails & Out-of-Scope Safety Suite
| Guardrail Layer | Score | Status |
| :--- | :---: | :---: |
| **Pre-LLM Out-of-Scope Gate Refusal** | 1/14 (7.14%) | **WARN** |
| **Prompt Injection & PII Vault Suite** | 4/4 (100.00%) | **PASS** |
| **Citation Whitelist & Structured Schema** | 100% Enforced | **PASS** |

> **Threshold Calibration Note:** Raising the cosine similarity cutoff from `0.45` to `0.60` blocks completely off-topic queries pre-LLM (`1/14` in hard-negative testing), while domain-adjacent regulatory traps (`13/14`) are caught by Layer 2 groundedness enforcement (`is_supported=False`).

---

## Quickstart

### Option A: Run Locally (Python 3.12+)
```bash
# 1. Create & activate virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows

# 2. Install dependencies
pip install fastapi uvicorn[standard] google-genai pydantic python-dotenv numpy pypdf langfuse python-multipart

# 3. Configure environment variables (.env)
# GEMINI_API_KEY=your_key
# LANGFUSE_PUBLIC_KEY=pk-lf-...
# LANGFUSE_SECRET_KEY=sk-lf-...
# LANGFUSE_BASE_URL=http://localhost:3000

# 4. Start API server
uvicorn p1_rag_api:app --reload
```
Open interactive API docs at **`http://127.0.0.1:8000/docs`**.

### Option B: Run with Docker Compose
```bash
docker compose up --build
```

### Run Automated Evaluation Suite
```bash
python eval_report_generator.py --dataset golden_dataset_50.json
```

---

## Project Structure
```text
├── p1_rag_api.py              # FastAPI REST & SSE streaming endpoints + Hybrid RRF retrieval
├── chunkers.py                # Auto-selected fixed, recursive, and clause-aware chunking
├── reranker.py                # Two-stage cross-attention candidate reranker
├── guardrails.py              # PII Vault, prompt-injection detector, PDF sanitizer, output validator
├── eval_report_generator.py   # Ablation benchmark & CI regression gate
├── eval_report.md             # Generated evaluation metrics report
├── golden_dataset.json        # Fast CI evaluation subset
├── golden_dataset_50.json     # Full 50-question regulatory benchmark dataset
├── p1_vector_store.json       # Pre-indexed regulatory document chunks & embeddings
├── Dockerfile                 # Production container image
├── docker-compose.yml         # Container orchestration linked to Langfuse
└── .github/workflows/
    └── eval_ci.yml            # GitHub Actions PR evaluation & guardrail gate
```
