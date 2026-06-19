FROM python:3.12-slim

WORKDIR /app

# Install deps first for layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code.
COPY app ./app

# Session DB lives here; mount a volume for persistence (see docker-compose.yml).
RUN mkdir -p /app/data

EXPOSE 8000

# Container-internal port is 8000 — Odysseus reaches it at
# http://senthora-boardroom:8000 over the compose network.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
