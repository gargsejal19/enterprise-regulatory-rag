import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError
from langfuse import get_client, observe
from pydantic import BaseModel

load_dotenv()

RERANK_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
INPUT_COST_PER_1M = 0.075
OUTPUT_COST_PER_1M = 0.30

langfuse = get_client()
_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


class ChunkScore(BaseModel):
    chunk_id: str
    relevance_score: float


class RerankResult(BaseModel):
    scores: list[ChunkScore]


@observe(name="stage2_llm_reranker", as_type="generation")
def rerank_candidates(query: str, chunks: list[dict], top_k: int = 4) -> list[dict]:
    if len(chunks) <= 1:
        return chunks[:top_k]

    candidates_text = "\n\n".join(
        f"ID: {c['chunk_id']}\nText: {c['text'][:600]}" for c in chunks
    )
    prompt = (
        f"Query: {query}\n\n"
        f"Score each candidate chunk from 0.0 to 1.0 for direct relevance to answering the query.\n\n"
        f"{candidates_text}"
    )

    for attempt in range(3):
        try:
            res = _client.models.generate_content(
                model=RERANK_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=RerankResult,
                    temperature=0.0,
                ),
            )
            usage = res.usage_metadata
            in_tok = getattr(usage, "prompt_token_count", 0) or 0
            out_tok = getattr(usage, "candidates_token_count", 0) or 0
            cost = round(
                (in_tok / 1_000_000) * INPUT_COST_PER_1M
                + (out_tok / 1_000_000) * OUTPUT_COST_PER_1M,
                6,
            )
            langfuse.update_current_generation(
                model=RERANK_MODEL,
                usage_details={"input": in_tok, "output": out_tok},
                cost_details={"total": cost},
            )
            parsed = RerankResult.model_validate_json(res.text)
            score_map = {s.chunk_id: s.relevance_score for s in parsed.scores}
            ranked = sorted(chunks, key=lambda c: score_map.get(c["chunk_id"], 0.0), reverse=True)
            return ranked[:top_k]
        except APIError:
            if attempt == 2:
                return chunks[:top_k]
            time.sleep(1.5 * (attempt + 1))

    return chunks[:top_k]