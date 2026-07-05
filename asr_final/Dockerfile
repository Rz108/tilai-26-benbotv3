# Dockerfile for the ASR image. Served via faster-whisper (CT2) with int8
# quantisation. The CT2 model weights are NOT included in this repo (see
# the root README) — place them in model_v2_turbo_ct2_step2500/ before
# building, or point ASR_MODEL at wherever you've put them.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_ROOT_USER_ACTION=ignore
ENV ASR_MODEL=./model_v2_turbo_ct2_step2500

WORKDIR /workspace

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD uvicorn asr_server:app --port 5001 --host 0.0.0.0
