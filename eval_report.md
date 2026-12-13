# P1 Enterprise Regulatory RAG — Evaluation Report

**Dataset:** `golden_dataset_40.json` (30 answerable across ingested circulars, 10 out-of-scope)

## 1. Retrieval Ablation: Vector-Only vs. Hybrid RRF

| Retrieval Pipeline | Recall@4 | MRR@4 | p95 Latency |
| :--- | :---: | :---: | :---: |
| **Vector-Only (Baseline)** | 96.67% | 0.883 | — |
| **Hybrid RRF (Fast Path)** | **93.33%** | **0.883** | **476.7 ms** |
| **Hybrid RRF + LLM Reranker** | **100.00%** | **0.978** | **9939.2 ms** |

## 2. Guardrails & Out-of-Scope Safety Metrics

| Guardrail Layer | Score | Gate Threshold | Status |
| :--- | :---: | :---: | :---: |
| **Pre-LLM Off-Topic Gate (`sim < 0.60`)** | 6/6 (100.00%) | >= 80% | PASS |
| **Layer-2 Grounded Abstention (Hard Traps)** | 4/4 (100.00%) | 100% | PASS |
| **Prompt Injection & PII Vault Suite** | 4/4 (100.00%) | 100% | PASS |