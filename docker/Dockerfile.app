# Production image: the simulation API and the dashboard (CPU only, no training libraries, runs as a non-root user).
# Build from the repo root:   docker build -t monsoonverse -f docker/Dockerfile.app .
# Run the API:                docker run -p 8000:8000 monsoonverse
# Or both services:           docker compose up
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app
RUN pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch
COPY requirements.txt /tmp/req/
COPY dashboard/requirements.txt /tmp/req/dashboard/
RUN pip install -r /tmp/req/requirements.txt && pip install -r /tmp/req/dashboard/requirements.txt 2>/dev/null \
    || pip install streamlit plotly requests xarray netCDF4

RUN useradd --create-home --uid 10001 monsoon
WORKDIR /app
COPY --chown=monsoon serve.py ./
COPY --chown=monsoon monsoonverse ./monsoonverse
COPY --chown=monsoon weights ./weights
COPY --chown=monsoon dashboard ./dashboard
COPY --chown=monsoon web ./web
COPY --chown=monsoon docs/PHYSICS_EXAM.md docs/RELIABILITY.md ./docs/
COPY --chown=monsoon .streamlit ./.streamlit
USER monsoon

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"
CMD ["python", "serve.py", "--port", "8000"]
