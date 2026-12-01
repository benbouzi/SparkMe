FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    python3-dev \
    ffmpeg \
    portaudio19-dev \    
    libasound-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt gunicorn
RUN pip install --no-cache-dir pyaudio

# Copy application code
COPY . .

# Create necessary directories with proper permissions
RUN mkdir -p /app/data/logs /app/data/data /app/logs && \
    chmod -R 777 /app/data /app/logs

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV LOGS_DIR=/app/data/logs
ENV DATA_DIR=/app/data/data
ENV PORT=8080

# Expose port (Cloud Run uses PORT env var)
EXPOSE 8080

# One worker only: interviews are kept in the memory of the process, and a
# second worker would not see the sessions of the first. Threads serve the
# concurrent requests; LLM calls run in their own pool (LLM_MAX_CONCURRENCY).
CMD exec gunicorn --bind :$PORT \
    --workers 1 \
    --threads ${GUNICORN_THREADS:-32} \
    --timeout 600 \
    --worker-class gthread \
    --access-logfile - \
    --error-logfile - \
    src.main_flask:app