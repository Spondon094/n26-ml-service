# ============================================================
# N26 ML Service — Dockerfile
# Builds a container that runs the FastAPI prediction service
# ============================================================

# Step 1 — Base image: official Python 3.11 slim version
# 'slim' means minimal OS — smaller image size
FROM python:3.11-slim

# Step 2 — Set working directory inside the container
# All subsequent commands run from this folder
WORKDIR /app

# Step 3 — Copy requirements first (before code)
# This is a Docker best practice — if code changes but
# requirements don't, Docker reuses the cached layer
COPY requirements.txt .

# Step 4 — Install all Python dependencies
RUN pip install --no-cache-dir --timeout=300 -r requirements.txt

# Step 5 — Copy the rest of the project into the container
COPY app/ ./app/
COPY model/ ./model/

# Step 6 — Expose port 8000 so it's accessible outside container
EXPOSE 8000

# Step 7 — Command to start the FastAPI server
# 0.0.0.0 means accept connections from outside the container
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]