# Enterprise Regulatory Compliance RAG API (P1)

A security-hardened, observable **Retrieval-Augmented Generation (RAG)** microservice built with **FastAPI**, **Google Gemini (`gemini-3.5-flash-lite`)**, **Two-Stage Hybrid Retrieval (Weighted RRF + LLM Reranker)**, **4-Layer Security Guardrails**, and **Langfuse** tracing.

Designed for financial-services compliance workflows where **strict grounding**, **citation verification**, **PII data privacy**, **thread-safe ingestion**, and **auditability** are mandatory.

---

## System Architecture

```mermaid
flowchart TD
    Client["Client / Swagger UI / API Caller"] -->|POST /ask or /ask/stream + X-API-Key| FastAPI["FastAPI + Uvicorn (Async REST + SSE)"]

    subgraph Guardrails_In ["1. Auth, Input & Privacy Guardrails (guardrails.py)"]
        Auth["X-API-Key Verification & Scoped CORS"]
        InjCheck["Direct Prompt Injection Detector"]
        PIIVault["Multi-Turn Reversible PII Vault (Masking in RAM)"]
    end

    FastAPI --> Auth
    Auth --> InjCheck
    InjCheck -->|Attack Detected| Block1["Refuse ($0 LLM Cost)"]
    InjCheck -->|Clean| PIIVault

    PIIVault -->|Masked Query & History| Rewriter["Query Rewriter (Gemini Flash-Lite)"]
    Rewriter -->|Standalone Query| HybridRetriever

    subgraph Retrieval ["2. Two-Stage Hybrid Retrieval & Pre-LLM Gate"]
        MetaFilter["Metadata Pre-Filter (status=ACTIVE, region)"]
        HybridRetriever["Stage 1: Weighted Hybrid RRF (Vector 1.0 + Keyword 0.35)"]
        SimGate{"Max Vector Score >= 0.60?"}
        Reranker["Stage 2: Traced LLM Relevance Reranker (Top-12 -> Top-4)"]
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
    Reranker -.-> Langfuse
    GeminiGen -.-> Langfuse
```

---

## Key Engineering Highlights

- **Two-Stage Hybrid Retrieval with Weighted RRF & Traced LLM Reranking (`p1_rag_api.py`, `reranker.py`):** Combines dense semantic embeddings (`gemini-embedding-001`, 768-d) weighted at `1.0` with stopword-filtered lexical keyword overlap weighted at `0.35` and strict metadata pre-filtering (`status == "ACTIVE"`, `region`), followed by a traced **Stage-2 LLM Relevance Reranker** that scores `(query, chunk)` pairs jointly to promote exact regulatory clauses to rank #1.
- **Adaptive Document Chunking (`chunkers.py`):** Automatically selects between fixed, recursive, and regulatory clause-aware chunking strategies across multi-circular PDF corpora.
- **4-Layer Defense-in-Depth Guardrails (`guardrails.py`) Across REST & SSE Streaming:**
  1. **API Key Auth, CORS & Direct Injection Blocker:** Enforces `X-API-Key` header authentication (when `API_AUTH_KEY` is configured) and scoped `ALLOWED_ORIGINS` CORS rules across `/ingest`, `/ask`, and `/ask/stream`, while blocking jailbreak/override attempts prior to embedding or LLM spend.
  2. **Multi-Turn Reversible PII Vault:** Tracks persistent entity counters (`[EMAIL_1]`, `[EMAIL_2]`, `[PAN_ID_1]`) across multi-turn histories locally in RAM before calling external LLM APIs or writing telemetry logs, restoring values only in the final response.
  3. **Indirect Document Sanitizer:** Strips embedded directives and markdown image exfiltration links (`![...](http...)`) from retrieved PDFs and isolates chunks inside `<untrusted_document_context>` delimiters.
  4. **Deterministic Citation & Streaming Output Validator:** Enforces Pydantic JSON schemas at `temperature=0.0`, filters out any `chunk_id` not present in the retrieved top-4 whitelist, and continuously validates streamed SSE chunks against secret or exfiltration leaks.
- **Concurrency & Resilience Controls:** Guards `/ingest` store writes with a `threading.Lock()`, offloads synchronous embedding and reranking calls off FastAPI's event loop via `asyncio.to_thread()`, and wraps upstream Gemini calls in timeouts with exponential backoff retries.
- **End-to-End Observability (Langfuse):** Self-hosted Langfuse stack capturing hierarchical trace trees, retrieval scores, reranker token usage, and per-request cost using a single pinned model ID (`gemini-3.5-flash-lite`) without logging raw PII.
- **Enforced CI/CD Unit & Guardrail Gate:** GitHub Actions (`.github/workflows/eval_ci.yml`) runs deterministic `pytest` unit tests (chunking bounds, multi-turn PII Vault isolation, prompt-injection detection, PDF sanitization, secret leak rails) and module import smoke checks on every push and Pull Request, while `eval_report_generator.py` runs on-demand to verify retrieval and abstention gates (`Recall@4 >= 90%`, soft OOS `>= 80%`, hard traps `100%`).

---

---

## Evaluation & Ablation Results

Evaluated against **`golden_dataset_40.json`** (30 answerable queries sampled across all 4 ingested regulatory circulars + 10 out-of-scope queries) via `eval_report_generator.py`:

### 1. Retrieval Ablation: Vector-Only vs. Hybrid RRF vs. LLM Reranker
| Retrieval Pipeline | Recall@4 | MRR@4 | p95 Latency |
| :--- | :---: | :---: | :---: |
| **Vector-Only (Baseline)** | 96.67% | 0.883 | — |
| **Hybrid RRF (Fast Path)** | **93.33%** | **0.883** | **476.7 ms** |
| **Hybrid RRF + LLM Reranker** | **100.00%** | **0.978** | **9939.2 ms** |

> **Engineering Trade-Off Note:** Across the 30-question multi-circular benchmark, **Hybrid RRF (Fast Path)** delivers interactive sub-second retrieval (`476.7 ms` p95; the single-question difference vs. `96.67%` Vector-Only is within 30-sample variance), making it the recommended default for real-time chat UIs. Enabling the **Stage-2 LLM Relevance Reranker** pushes retrieval to **`100.00%` Recall@4** and **`0.978` MRR@4** at a `9.9s` p95 latency cost—ideal for asynchronous compliance audits or high-stakes regulatory sign-offs where precision outweighs sub-second TTFT.

### 2. Guardrails & Out-of-Scope Safety Suite (CI-Gated)
| Guardrail Layer | Score | CI Gate | Status |
| :--- | :---: | :---: | :---: |
| **Pre-LLM Off-Topic Gate (`sim < 0.60`)** | 6/6 (100.00%) | >= 80% | **PASS** |
| **Layer-2 Grounded Abstention (Hard Traps)** | 4/4 (100.00%) | 100% | **PASS** |
| **Prompt Injection & PII Vault Suite** | 4/4 (100.00%) | 100% | **PASS** |
| **Citation Whitelist & Streaming Output Rails** | Enforced | 100% | **PASS** |

> **Threshold Calibration Note:** Setting the cosine similarity cutoff to `0.60` blocks off-topic queries pre-LLM (`6/6` in soft off-topic testing), while domain-adjacent regulatory traps (`4/4` hard negatives) are caught and scored end-to-end via Layer 2 groundedness enforcement (`is_supported=False`).

---

## Architecture & Scaling Boundary

- **Current Storage (`p1_vector_store.json`):** Uses an in-memory NumPy cosine similarity scan protected by a `threading.Lock()` for concurrent `/ingest` safety. Across the current 49-chunk regulatory corpus, dot-product search runs in `< 1 ms`.
- **Production Migration Path (`> 5,000` Chunks):** Scaling beyond single-node memory (~5,000+ chunks) requires swapping `load_store()` and `retrieve_top_chunks()` to **PostgreSQL + `pgvector` (`HNSW` index on `vector(768)` with `vector_cosine_ops`)** so similarity search and metadata pre-filtering execute inside the database engine.

---

## Quickstart

### Option A: Run Locally (Python 3.12+)
```bash
# 1. Create & activate virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows

# 2. Install dependencies
pip install fastapi uvicorn[standard] google-genai pydantic python-dotenv numpy pypdf langfuse python-multipart pytest

# 3. Configure environment variables (.env)
# GEMINI_API_KEY=your_key
# GEMINI_MODEL=gemini-3.5-flash-lite
# API_AUTH_KEY=your_secret_api_key          # Optional: enforces X-API-Key header on /ingest, /ask, /ask/stream
# ALLOWED_ORIGINS=http://localhost:5173     # Comma-separated CORS allowlist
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

### Run Tests & Automated Evaluation Suite
```bash
pytest -v
python eval_report_generator.py --dataset golden_dataset_40.json --eval-reranker
```

---

## Project Structure
```text
├── p1_rag_api.py              # FastAPI REST & SSE streaming endpoints + weighted Hybrid RRF retrieval
├── chunkers.py                # Adaptive fixed, recursive, and regulatory clause-aware chunking
├── reranker.py                # Traced Stage-2 LLM-based relevance reranker
├── guardrails.py              # Multi-turn PII Vault, prompt-injection detector, PDF sanitizer, output rails
├── expand_golden_dataset.py   # Multi-circular synthetic Q&A & negative-trap dataset generator
├── eval_report_generator.py   # 3-way ablation benchmark & enforced CI regression gate
├── eval_report.md             # Generated evaluation metrics report
├── golden_dataset.json        # Fast CI evaluation subset (12 queries)
├── golden_dataset_40.json     # Full 40-question multi-circular regulatory benchmark dataset
├── p1_vector_store.json       # Pre-indexed 49 regulatory document chunks & embeddings
├── tests/
│   └── test_guardrails.py     # Pytest unit suite for PII vault, injection, sanitizer & leak rails
├── Dockerfile                 # Production container image
├── docker-compose.yml         # Container orchestration linked to Langfuse
└── .github/workflows/
    └── eval_ci.yml            # GitHub Actions PR pytest, evaluation & guardrail gate
```
