# Development image: Linux + CPU PyTorch + training/eval libraries + the organisers' kit.
# Mirrors the judge's sandbox (Linux, CPU only). Build from the repo root:
#   docker build -t monsoonverse-dev -f docker/Dockerfile .
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch
COPY requirements.txt requirements-dev.txt /tmp/req/
RUN pip install -r /tmp/req/requirements-dev.txt
COPY dashboard/requirements.txt /tmp/req/dashboard.txt
RUN pip install -r /tmp/req/dashboard.txt

WORKDIR /work
EXPOSE 8000 8501
CMD ["python", "serve.py", "--port", "8000"]
