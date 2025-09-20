FROM python:3.11-slim

# Security hardening
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app
COPY app/ ./app/
COPY streamlit.toml ./

# Non-root user
RUN useradd -m appuser
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',8501))" || exit 1

CMD ["python","-m","streamlit","run","app/fraud_poc_app.py","--server.port","8501","--server.address","0.0.0.0"]
