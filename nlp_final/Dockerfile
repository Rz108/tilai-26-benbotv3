# Dockerfile for the NLP image. Pure BM25 + regex/heuristics, no embedding
# model, no reranker, no LLM at inference.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_ROOT_USER_ACTION=ignore

WORKDIR /workspace

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD uvicorn nlp_server:app --port 5004 --host 0.0.0.0
