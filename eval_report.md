# P1 Enterprise Regulatory RAG — Evaluation Report

**Dataset:** `golden_dataset_50.json` (36 answerable, 14 out-of-scope)

## 1. Retrieval Ablation: Vector-Only vs. Hybrid Search (Vector + Keyword RRF)

| Metric | Vector-Only (Baseline) | Hybrid RRF (Production) | Delta |
| :--- | :---: | :---: | :---: |
| **Recall@4** | 100.00% | **100.00%** | **+0.00%** |
| **MRR@4** | 0.958 | **0.898** | **-0.060** |
| **p95 Retrieval Latency** | — | **427.6 ms** | — |

## 2. Guardrails & Out-of-Scope Safety Metrics

| Guardrail Layer | Score | Status |
| :--- | :---: | :---: |
| **Pre-LLM Out-of-Scope Gate Refusal** | 0/14 (0.00%) | WARN |
| **Prompt Injection & PII Vault Suite** | 4/4 (100.00%) | PASS |
