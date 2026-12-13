# Reproducible environment for LAHA-SHAP-XGB.
#   docker build -t laha .
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/results:/app/results" laha ./run_all.sh
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .
COPY . .
CMD ["python", "-m", "pytest", "-q", "tests"]
