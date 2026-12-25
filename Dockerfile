FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY fraudshield ./fraudshield
COPY static ./static
COPY artifacts ./artifacts
EXPOSE 8000
CMD ["sh","-c","uvicorn fraudshield.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
