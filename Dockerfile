# Same Python version as your venv (3.14), so behaviour matches
FROM python:3.14-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# Install packages FIRST: Docker caches this layer, so rebuilds after code changes are fast
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# Then copy only what the API needs
COPY src/ src/
COPY app/ app/
COPY models/fraud_model.joblib models/fraud_model.joblib

# Don't run as root (basic security)
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]