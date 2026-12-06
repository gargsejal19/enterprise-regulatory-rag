import hashlib
import json
import os
import re
from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

STORE_PATH = Path("p1_vector_store.json")
app = FastAPI(title="P1 Enterprise Regulatory RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- 1. Persistent JSON Vector Store & Retrieval Helpers ---
def load_store() -> list[dict]:
    if STORE_PATH.exists():
        return json.loads(STORE_PATH.read_text(encoding="utf-8"))
    return []


def save_store(records: list[dict]) -> None:
    STORE_PATH.write_text(json.dumps(records, indent=2), encoding="utf-8")


def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def embed_text(text: str, task_type: str) -> list[float]:
    res = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=768),
    )
    vec = np.array(res.embeddings[0].values, dtype="float32")
    norm = np.linalg.norm(vec)
    return (vec / norm if norm > 0 else vec).tolist()


def chunk_page_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    chunks = []
    start = 0
    while start < len(clean):
        end = start + chunk_size
        chunks.append(clean[start:end])
        start += chunk_size - overlap
    return chunks


async def rewrite_query(question: str, history: list[dict]) -> str:
    """Rewrite follow-up questions into standalone queries using recent chat turns."""
    if not history:
        return question  # Turn 1 optimization: $0 cost, 0ms extra latency

    recent = "\n".join(f"{m['role']}: {m['text']}" for m in history[-4:])
    res = await client.aio.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"Chat History:\n{recent}\n\nFollow-up Question: {question}",
        config=types.GenerateContentConfig(
            system_instruction=(
                "Rewrite the Follow-up Question into a self-contained standalone search query "
                "using the Chat History. Replace pronouns ('it', 'that', 'those') with the exact "
                "policy or entity discussed. Output ONLY the rewritten query."
            ),
            temperature=0.0,
        ),
    )
    return res.text.strip()


def retrieve_top_chunks(search_query: str, region: str) -> tuple[list[dict], bool]:
    """Filter by metadata, run Hybrid Search (Vector + Keyword RRF), and enforce min similarity."""
    store = load_store()
    candidates = [
        c for c in store
        if c["status"] == "ACTIVE" and c["region"] in (region, "GLOBAL")
    ]
    if not candidates:
        return [], False

    q_vec = np.array(embed_text(search_query, "RETRIEVAL_QUERY"), dtype="float32")
    q_words = set(re.findall(r"[a-z0-9-]+", search_query.lower()))

    for c in candidates:
        c["_vec_score"] = float(np.dot(q_vec, np.array(c["vector"], dtype="float32")))
        c_words = set(re.findall(r"[a-z0-9-]+", c["text"].lower()))
        c["_kw_score"] = len(q_words & c_words)

    if max(c["_vec_score"] for c in candidates) < 0.45:
        return [], False

    vec_ranked = sorted(candidates, key=lambda x: x["_vec_score"], reverse=True)
    kw_ranked = sorted(candidates, key=lambda x: x["_kw_score"], reverse=True)

    rrf_scores = {c["chunk_id"]: 0.0 for c in candidates}
    for rank, c in enumerate(vec_ranked, start=1):
        rrf_scores[c["chunk_id"]] += 1.0 / (60 + rank)
    for rank, c in enumerate(kw_ranked, start=1):
        rrf_scores[c["chunk_id"]] += 1.0 / (60 + rank)

    top_chunks = sorted(candidates, key=lambda x: rrf_scores[x["chunk_id"]], reverse=True)[:4]
    return top_chunks, True


# --- 2. Pydantic Schemas ---
class IngestResponse(BaseModel):
    filename: str
    pages_parsed: int
    total_chunks_extracted: int
    new_chunks_embedded: int
    duplicates_skipped: int
    total_store_chunks: int


class AskRequest(BaseModel):
    question: str
    region: Literal["US", "EU", "IN", "GLOBAL"] = "GLOBAL"
    history: list[dict] = []


class Citation(BaseModel):
    chunk_id: str
    source_file: str
    page: int
    quote: str = Field(description="Exact verbatim snippet from the chunk supporting the answer")


class RAGAnswer(BaseModel):
    is_supported: bool
    answer: str
    citations: list[Citation]


# --- 3. Endpoint 1: POST /ingest ---
@app.post("/ingest", response_model=IngestResponse)
async def ingest_pdf(
    file: UploadFile = File(...),
    region: Literal["US", "EU", "IN", "GLOBAL"] = Form("GLOBAL"),
    status: Literal["ACTIVE", "ARCHIVED"] = Form("ACTIVE"),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await file.read()
    reader = PdfReader(BytesIO(pdf_bytes))

    store = load_store()
    existing_hashes = {item["content_hash"] for item in store}

    total_extracted = 0
    new_embedded = 0
    duplicates_skipped = 0

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        page_chunks = chunk_page_text(raw_text)

        for idx, chunk_text in enumerate(page_chunks, start=1):
            total_extracted += 1
            c_hash = compute_sha256(chunk_text)

            if c_hash in existing_hashes:
                duplicates_skipped += 1
                continue

            chunk_id = f"{Path(file.filename).stem}_p{page_num}_c{idx}_{c_hash[:6]}"
            vector = embed_text(chunk_text, "RETRIEVAL_DOCUMENT")

            store.append({
                "chunk_id": chunk_id,
                "content_hash": c_hash,
                "source_file": file.filename,
                "page": page_num,
                "region": region,
                "status": status,
                "text": chunk_text,
                "vector": vector,
            })
            existing_hashes.add(c_hash)
            new_embedded += 1

    save_store(store)
    return IngestResponse(
        filename=file.filename,
        pages_parsed=len(reader.pages),
        total_chunks_extracted=total_extracted,
        new_chunks_embedded=new_embedded,
        duplicates_skipped=duplicates_skipped,
        total_store_chunks=len(store),
    )


# --- 4. Endpoint 2: POST /ask (Non-Streaming Structured JSON) ---
@app.post("/ask", response_model=RAGAnswer)
async def ask_policy(request: AskRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    standalone_query = await rewrite_query(request.question, request.history)
    top_chunks, supported = retrieve_top_chunks(standalone_query, request.region)
    if not supported:
        return RAGAnswer(
            is_supported=False,
            answer="I cannot answer this from the ingested regulatory documents.",
            citations=[],
        )

    valid_chunk_ids = {c["chunk_id"] for c in top_chunks}
    context_block = "\n\n".join(
        f"[{c['chunk_id']} | File: {c['source_file']} | Page: {c['page']}]\n{c['text']}"
        for c in top_chunks
    )

    response = await client.aio.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"Context:\n{context_block}\n\nQuestion: {standalone_query}",
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are an Enterprise Regulatory Compliance Assistant. "
                "Answer ONLY using the provided Context chunks. "
                "Cite exact chunk_ids and include short verbatim quotes. "
                "If the context does not contain the answer, set is_supported=False."
            ),
            response_mime_type="application/json",
            response_schema=RAGAnswer,
            temperature=0.0,
        ),
    )

    parsed = RAGAnswer.model_validate_json(response.text)
    parsed.citations = [cit for cit in parsed.citations if cit.chunk_id in valid_chunk_ids]
    if not parsed.citations:
        parsed.is_supported = False
    return parsed


# --- 5. Endpoint 3: POST /ask/stream (SSE Streaming + Memory + Citations) ---
@app.post("/ask/stream")
async def ask_policy_stream(request: AskRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    standalone_query = await rewrite_query(request.question, request.history)
    top_chunks, supported = retrieve_top_chunks(standalone_query, request.region)

    async def event_generator():
        citations_payload = [
            {
                "chunk_id": c["chunk_id"],
                "source_file": c["source_file"],
                "page": c["page"],
                "quote": c["text"][:220] + ("..." if len(c["text"]) > 220 else ""),
            }
            for c in top_chunks
        ]
        yield f"data: {json.dumps({'type': 'meta', 'rewritten_query': standalone_query, 'citations': citations_payload})}\n\n"

        if not supported:
            yield f"data: {json.dumps({'type': 'token', 'text': 'I cannot answer this from the ingested regulatory documents.'})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        context_block = "\n\n".join(
            f"[{c['chunk_id']} | File: {c['source_file']} | Page: {c['page']}]\n{c['text']}"
            for c in top_chunks
        )
        stream = await client.aio.models.generate_content_stream(
            model="gemini-3.5-flash-lite",
            contents=f"Context:\n{context_block}\n\nQuestion: {standalone_query}",
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are an Enterprise Regulatory Compliance Assistant. "
                    "Answer concisely using ONLY the provided Context chunks and reference [chunk_id] inline."
                ),
                temperature=0.0,
            ),
        )
        async for chunk in stream:
            if chunk.text:
                yield f"data: {json.dumps({'type': 'token', 'text': chunk.text})}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")