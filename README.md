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
