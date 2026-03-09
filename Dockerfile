FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY README.md ./

RUN pip install --no-cache-dir uv && \
    uv pip install --system --no-cache -e .

COPY gradio_app.py ./
COPY pocket_tts/ ./pocket_tts/
COPY scripts/ ./scripts/

ENV PYTHONUNBUFFERED=1

EXPOSE 7860

CMD ["python", "gradio_app.py", "--share", "--port", "7860", "--host", "0.0.0.0"]
