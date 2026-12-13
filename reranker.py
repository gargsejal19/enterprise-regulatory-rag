import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()


class RerankScore(BaseModel):
    chunk_id: str
    relevance_score: float


class RerankBatch(BaseModel):
    scores: list[RerankScore]


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing from environment/.env")
    return genai.Client(api_key=api_key)


def rerank_candidates(query: str, candidates: list[dict], top_k: int = 4) -> list[dict]:
    if len(candidates) <= top_k:
        return candidates

    formatted = "\n\n".join(
        f"ID: {c['chunk_id']}\nText: {c['text'][:450]}" for c in candidates
    )
    prompt = (
        f"Query: {query}\n\n"
        f"Score each candidate chunk from 0.0 (irrelevant) to 1.0 (directly answers the query).\n\n"
        f"{formatted}"
    )
    try:
        client = _get_client()
        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=RerankBatch,
                temperature=0.0,
            ),
        )
        parsed = RerankBatch.model_validate_json(res.text)
        score_map = {item.chunk_id: item.relevance_score for item in parsed.scores}
        reranked = sorted(
            candidates,
            key=lambda c: score_map.get(c["chunk_id"], c.get("_vec_score", 0.0)),
            reverse=True,
        )
        return reranked[:top_k]
    except Exception:
        return candidates[:top_k]