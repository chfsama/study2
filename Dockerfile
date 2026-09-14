FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

LABEL maintainer="Brain Tumor MRI Analysis Team"
LABEL description="Brain Tumor MRI Classification and Segmentation Web Application"

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    GRADIO_SERVER_NAME="0.0.0.0" \
    GRADIO_SERVER_PORT=7860

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir \
        scipy>=1.10.0 \
        tqdm>=4.65.0 \
        pandas>=2.0.0

# Copy application code
COPY . .

# Create directories for models and checkpoints
RUN mkdir -p /app/checkpoints /app/checkpoints_segmentation \
    /app/checkpoints_multitask /app/saved_models

# Expose ports
EXPOSE 7860  # Gradio UI
EXPOSE 8000  # FastAPI

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import torch; print('Health check passed')" || exit 1

# Default command (can be overridden)
CMD ["python", "gradio_app.py"]

# Alternative commands:
# For API server:   CMD ["uvicorn", "api_service:app", "--host", "0.0.0.0", "--port", "8000"]
# For training:     CMD ["python", "train.py"]
# For segmentation: CMD ["python", "train_segmentation.py"]
