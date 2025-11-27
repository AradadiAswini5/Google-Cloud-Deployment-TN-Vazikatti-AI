FROM python:3.11-slim

WORKDIR /app

# Install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files (including data/, templates/, static/)
COPY . .

# Build FAISS index from data/ inside the image
RUN python build_index.py

# Cloud Run will set PORT, default to 8080
ENV PORT=8080
EXPOSE 8080

# Run with gunicorn
CMD ["gunicorn", "-b", "0.0.0.0:8080", "app:app"]
