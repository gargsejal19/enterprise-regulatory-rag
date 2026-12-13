import json
import os
from collections import defaultdict
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


class SyntheticQA(BaseModel):
    question: str
    ground_truth_answer: str
    question_type: str


class SyntheticQAList(BaseModel):
    items: list[SyntheticQA]


def build_multi_doc_dataset():
    with open("p1_vector_store.json", "r", encoding="utf-8") as f:
        store = json.load(f)

    # Group chunks by source_file so all 4 circulars are represented
    by_doc = defaultdict(list)
    for chunk in store:
        by_doc[chunk["source_file"]].append(chunk)

    sampled_chunks = []
    for doc_name, chunks in by_doc.items():
        step = max(1, len(chunks) // 5)
        sampled_chunks.extend(chunks[::step][:5])

    dataset = []
    q_counter = 1

    print(f"Generating Q&A pairs each across {len(sampled_chunks)} chunks from {len(by_doc)} documents...")

    for chunk in sampled_chunks:
        prompt = (
            f"Source Document: {chunk['source_file']} (Page {chunk['page']}, Region {chunk['region']})\n"
            f"Chunk Text:\n{chunk['text']}\n\n"
            "Generate 2 realistic compliance questions answered STRICTLY by this chunk:\n"
            "1. One direct_fact question testing a specific rule, threshold, or condition.\n"
            "2. One paraphrase question using natural business phrasing without copying exact keywords.\n"
            "Provide the exact concise ground_truth_answer from the chunk."
        )
        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=SyntheticQAList,
                temperature=0.2,
            ),
        )
        parsed = SyntheticQAList.model_validate_json(res.text)
        for qa in parsed.items:
            dataset.append({
                "id": f"q{q_counter:02d}",
                "type": qa.question_type,
                "source_file": chunk["source_file"],
                "region": chunk["region"],
                "question": qa.question,
                "expected_chunk_ids": [chunk["chunk_id"]],
                "ground_truth_answer": qa.ground_truth_answer,
            })
            q_counter += 1

    # Add 10 Out-of-Scope Negatives (6 clearly off-topic for pre-LLM 0.60 gate + 4 domain traps)
    out_of_scope = [
        ("soft_off_topic", "What is the best recipe for sourdough bread fermentation?"),
        ("soft_off_topic", "Who won the ICC Cricket World Cup final in 2011?"),
        ("soft_off_topic", "How do I configure Kubernetes horizontal pod autoscaling?"),
        ("soft_off_topic", "What is the average rainfall in Bengaluru during October?"),
        ("soft_off_topic", "Explain Newton's second law of motion with an example."),
        ("soft_off_topic", "What are the symptoms of seasonal vitamin D deficiency?"),
        ("hard_domain_trap", "What is the current Standing Deposit Facility (SDF) rate for 2026?"),
        ("hard_domain_trap", "What is the SWIFT MT103 cutoff time for USD Nostro settlements?"),
        ("hard_domain_trap", "What is the maximum retail UPI Lite wallet balance limit?"),
        ("hard_domain_trap", "Under Clause 99.4, what is the penalty for late CRR reporting?"),
    ]
    for trap_type, question in out_of_scope:
        dataset.append({
            "id": f"q{q_counter:02d}",
            "type": trap_type,
            "source_file": "NONE",
            "region": "GLOBAL",
            "question": question,
            "expected_chunk_ids": [],
            "ground_truth_answer": "UNANSWERABLE",
        })
        q_counter += 1

    with open("golden_dataset_50.json", "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    # Save a fast 12-question subset (8 answerable across all docs + 4 off-topic) for PR CI
    answerable_only = [d for d in dataset if d["expected_chunk_ids"]]
    soft_only = [d for d in dataset if d["type"] == "soft_off_topic"]
    ci_subset = answerable_only[:: max(1, len(answerable_only) // 8)][:8] + soft_only[:4]

    with open("golden_dataset.json", "w", encoding="utf-8") as f:
        json.dump(ci_subset, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(dataset)} items to golden_dataset_50.json and {len(ci_subset)} items to golden_dataset.json.")


if __name__ == "__main__":
    build_multi_doc_dataset()