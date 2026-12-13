FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      fastapi \
      "uvicorn[standard]" \
      google-genai \
      pydantic \
      python-dotenv \
      numpy \
      pypdf \
      langfuse \
      python-multipart

COPY p1_rag_api.py guardrails.py chunkers.py reranker.py p1_vector_store.json ./

EXPOSE 8000

CMD ["uvicorn", "p1_rag_api:app", "--host", "0.0.0.0", "--port", "8000"]