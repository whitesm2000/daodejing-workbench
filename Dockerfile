# Read-only hosted demo (Render, HuggingFace Docker Spaces, or any container host).
# Only the web/core dependencies are installed: no PyTorch, MLX or PDF libraries are needed to browse the corpus.
FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir numpy fastapi "uvicorn[standard]" jinja2 python-multipart

COPY pyproject.toml LICENSE README.md ./
COPY src/ ./src/
COPY ddj_workbench/ ./ddj_workbench/
COPY data/raw/ ./data/raw/
COPY data/processed/ ./data/processed/

# data/processed/daodejing.sqlite is not committed: rebuild it deterministically from data/raw.
RUN PYTHONPATH=src python -m ddj_workbench.cli build

ENV DDJ_READ_ONLY=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src PORT=7860

EXPOSE 7860

CMD ["sh", "-c", "python -m ddj_workbench.cli serve --host 0.0.0.0 --port ${PORT:-7860}"]
