FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

WORKDIR /app

COPY requirements-docker.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-docker.txt

RUN useradd --create-home app && install -d -o app -g app /output
COPY LICENSE README.md demo.py pyproject.toml ./
COPY sleep_states/ ./sleep_states/
COPY tests/ ./tests/
COPY data/ ./data/
COPY docs/ ./docs/
COPY results/results.json ./results/results.json

USER app
CMD ["python", "demo.py", "--output-dir", "/output"]
