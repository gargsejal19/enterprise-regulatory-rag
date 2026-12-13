# P1 Enterprise Regulatory RAG — Evaluation Report

**Dataset:** `golden_dataset_50.json` (36 answerable, 14 out-of-scope)

## 1. Retrieval Ablation: Vector-Only vs. Hybrid Search (Vector + Keyword RRF)

| Metric | Vector-Only (Baseline) | Hybrid RRF (Production) | Delta |
| :--- | :---: | :---: | :---: |
| **Recall@4** | 100.00% | **97.22%** | **-2.78%** |
| **MRR@4** | 0.931 | **0.824** | **-0.106** |
| **p95 Retrieval Latency** | — | **3970.7 ms** | — |

## 2. Guardrails & Out-of-Scope Safety Metrics

| Guardrail Layer | Score | Status |
| :--- | :---: | :---: |
| **Pre-LLM Out-of-Scope Gate Refusal** | 1/14 (7.14%) | WARN |
| **Prompt Injection & PII Vault Suite** | 4/4 (100.00%) | PASS |
