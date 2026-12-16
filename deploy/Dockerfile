# Slim inference image: ONNX Runtime + FastAPI, no PyTorch (~10x smaller than a torch image).
FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_DIR=/app/artifacts/serving
WORKDIR /app
COPY deploy/requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt
COPY src/quantnews/__init__.py src/quantnews/__init__.py
COPY src/quantnews/monitoring src/quantnews/monitoring
COPY src/quantnews/serving/__init__.py src/quantnews/serving/app.py src/quantnews/serving/
COPY artifacts/serving artifacts/serving
ENV PYTHONPATH=/app/src
RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8080/healthz')"
CMD ["uvicorn", "quantnews.serving.app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2"]
