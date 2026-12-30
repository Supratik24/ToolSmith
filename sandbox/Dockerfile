# ToolSmith sandbox: runs generated tools and their pytest tests.
# The runner starts it with: no network, 256 MB RAM, 0.5 CPU, read-only root, all caps dropped.
FROM python:3.11-slim

RUN pip install --no-cache-dir pytest==8.* pytest-timeout==2.* pandas numpy matplotlib \
    && useradd --create-home --uid 1000 sandbox \
    && mkdir /workspace && chown sandbox:sandbox /workspace

ENV MPLBACKEND=Agg MPLCONFIGDIR=/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER sandbox
WORKDIR /workspace
CMD ["python", "-m", "pytest", "-q"]
