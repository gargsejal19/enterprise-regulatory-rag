# Enterprise Regulatory Compliance RAG API (P1)

A production-grade, observable, and security-hardened **Retrieval-Augmented Generation (RAG)** microservice built with **FastAPI**, **Google Gemini**, **Hybrid Search (Vector + Keyword RRF)**, **LLM Relevance Reranking**, **4-Layer Security Guardrails**, and **Langfuse** tracing.

Designed for financial-services compliance workflows where **strict grounding**, **citation verification**, **PII data privacy**, and **auditability** are mandatory.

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

    subgraph Retrieval ["2. Hybrid Retrieval, Pre-LLM Gate & Reranker"]
        HybridRetriever["Hybrid Search: Cosine Vector + Keyword RRF"]
        MetaFilter["Metadata Pre-Filter (status=ACTIVE, region)"]
        SimGate{"Max Vector Score >= 0.60?"}
        Reranker["Optional Stage-2 LLM Relevance Reranker"]
    end

    MetaFilter --- HybridRetriever
    HybridRetriever --> SimGate
    SimGate -->|Below Threshold| Block2["Gate Blocked ($0 Generation Cost)"]
    SimGate -->|Pass| Reranker
    Reranker --> ContextSanitizer

    subgraph Generation ["3. Grounded Generation & Output Rails"]
        ContextSanitizer["PDF Chunk Sanitizer + XML Delimiters"]
        GeminiGen["Gemini Structured Output (temperature=0.0, Pydantic)"]
        CiteCheck["Citation Whitelist & Streaming Output Safety Validator"]
        PIIRestore["PII Vault Restoration (Final Response Only)"]
    end

    ContextSanitizer --> GeminiGen
    GeminiGen --> CiteCheck
    CiteCheck --> PIIRestore
    PIIRestore -->|Verified JSON / SSE Stream| Client

    FastAPI -.->|Async OpenTelemetry Spans & Cost| Langfuse[("Self-Hosted Langfuse (Docker)")]
    Rewriter -.-> Langfuse
    HybridRetriever -.-> Langfuse
    GeminiGen -.-> Langfuse
```

---

## Key Engineering Highlights

- **Hybrid Search with Reciprocal Rank Fusion (RRF) & Two-Stage Reranking (`p1_rag_api.py`, `reranker.py`):** Combines dense semantic embeddings (`gemini-embedding-001`) with lexical keyword overlap and strict metadata pre-filtering (`status == "ACTIVE"`, `region`), followed by an optional **Stage-2 LLM Relevance Reranker** that scores `(query, chunk)` pairs jointly to promote exact regulatory clauses to rank #1.
- **Adaptive Document Chunking (`chunkers.py`):** Automatically selects between fixed, recursive, and regulatory clause-aware chunking strategies across multi-circular PDF corpora.
- **4-Layer Defense-in-Depth Guardrails (`guardrails.py`) Across REST & SSE Streaming:**
  1. **Direct Injection Blocker:** Blocks jailbreak/override attempts prior to embedding or LLM spend on both `/ask` and `/ask/stream`.
  2. **Reversible PII Vault:** Masks sensitive identifiers (`EMAIL`, `PHONE`, `PAN_ID`, `CARD_OR_SSN`) locally in RAM before calling external LLM APIs or writing telemetry logs, restoring values only in the final response.
  3. **Indirect Document Sanitizer:** Strips embedded directives and markdown image exfiltration links (`![...](http...)`) from retrieved PDFs and isolates chunks inside `<untrusted_document_context>` delimiters.
  4. **Deterministic Citation & Streaming Output Validator:** Enforces Pydantic JSON schemas at `temperature=0.0`, filters out any `chunk_id` not present in the retrieved top-4 whitelist, and continuously validates streamed SSE chunks against secret or exfiltration leaks.
- **End-to-End Observability (Langfuse):** Self-hosted Langfuse stack capturing hierarchical trace trees, retrieval scores, input/output token counts, and per-request cost without logging raw PII.
- **Enforced CI/CD Regression Gate:** GitHub Actions (`.github/workflows/eval_ci.yml`) runs guardrail unit assertions, multi-circular `Recall@4` checks, and out-of-scope refusal gates on every push and Pull Request.

---

---

## Evaluation & Ablation Results

Evaluated against **`golden_dataset_40.json`** (30 answerable queries sampled across all 4 ingested regulatory circulars + 10 out-of-scope queries) via `eval_report_generator.py`:

### 1. Retrieval Ablation: Vector-Only vs. Hybrid RRF vs. LLM Reranker
| Retrieval Pipeline | Recall@4 | MRR@4 | p95 Latency |
| :--- | :---: | :---: | :---: |
| **Vector-Only (Baseline)** | 96.67% | 0.883 | — |
| **Hybrid RRF (Fast Path)** | **93.33%** | **0.869** | **523.1 ms** |
| **Hybrid RRF + LLM Reranker** | **93.33%** | **0.894** | **4366.8 ms** |

> **Engineering Trade-Off Note:** Across the 49-chunk multi-circular corpus, **Hybrid RRF (Fast Path)** delivers sub-second retrieval (`523.1 ms` p95), while enabling the **Stage-2 LLM Relevance Reranker** improves ranking precision (**MRR@4** rises from `0.869` to **`0.894`**, outperforming the vector baseline) at the cost of an extra LLM scoring pass (`~4.37s` p95).

### 2. Guardrails & Out-of-Scope Safety Suite (CI-Gated)
| Guardrail Layer | Score | CI Gate | Status |
| :--- | :---: | :---: | :---: |
| **Pre-LLM Off-Topic Gate (`sim < 0.60`)** | 6/6 (100.00%) | >= 80% | **PASS** |
| **Prompt Injection & PII Vault Suite** | 4/4 (100.00%) | 100% | **PASS** |
| **Citation Whitelist & Streaming Output Rails** | Enforced | 100% | **PASS** |

> **Threshold Calibration Note:** Setting the cosine similarity cutoff to `0.60` blocks off-topic queries pre-LLM (`6/6` in soft off-topic testing), while domain-adjacent regulatory traps (`4/4` hard negatives) are caught by Layer 2 groundedness enforcement (`is_supported=False`).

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
├── chunkers.py                # Adaptive fixed, recursive, and regulatory clause-aware chunking
├── reranker.py                # Stage-2 LLM-based relevance reranker
├── guardrails.py              # PII Vault, prompt-injection detector, PDF sanitizer, output validator
├── expand_golden_dataset.py   # Multi-circular synthetic Q&A & negative-trap dataset generator
├── eval_report_generator.py   # 3-way ablation benchmark & enforced CI regression gate
├── eval_report.md             # Generated evaluation metrics report
├── golden_dataset.json        # Fast CI evaluation subset (12 queries)
├── golden_dataset_40.json     # Full 40-question multi-circular regulatory benchmark dataset
├── p1_vector_store.json       # Pre-indexed 49 regulatory document chunks & embeddings
├── Dockerfile                 # Production container image
├── docker-compose.yml         # Container orchestration linked to Langfuse
└── .github/workflows/
    └── eval_ci.yml            # GitHub Actions PR evaluation & guardrail gate
```
