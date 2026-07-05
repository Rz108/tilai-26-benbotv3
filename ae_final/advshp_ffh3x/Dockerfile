# v33_search agent server. Pure NumPy rule logic + escape search (no GPU/torch).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
WORKDIR /workspace

RUN pip install -U pip
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Agent endpoint server (POST /ae, POST /reset, GET /health)
CMD uvicorn ae_server:app --port 5003 --host 0.0.0.0
