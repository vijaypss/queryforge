FROM python:3.12-slim

WORKDIR /app

# Install deps first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Project
COPY . .
ENV PYTHONPATH=/app/src:/app

# Build the demo SQLite databases at image build time
RUN python scripts/seed.py

EXPOSE 8000
CMD ["uvicorn", "queryforge.api:app", "--host", "0.0.0.0", "--port", "8000", "--app-dir", "src"]
