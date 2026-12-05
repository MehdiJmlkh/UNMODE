FROM python:3.10-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

RUN git clone https://github.com/openai/human-eval.git /opt/human-eval && \
    pip install --no-cache-dir -e /opt/human-eval