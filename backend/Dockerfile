# OcuScan Clinical Diagnostic Engine Dockerfile
FROM python:3.13-slim

# Prevent Python from writing .pyc and buffer stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install required system packages for OpenCV and image operations
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip

# Pinned dependencies; PyTorch from the CPU index keeps the image small
# (~500MB instead of 4GB GPU wheels)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Copy backend source code and trained weights (if the weights are stored
# with Git LFS, run `git lfs pull` first; pointer files fail the build here)
COPY . .
RUN python -c "import glob,sys; bad=[p for p in glob.glob('model/*.pth') if open(p,'rb').read(7)==b'version']; sys.exit('Git LFS pointer instead of weights: ' + ', '.join(bad) + '. Run git lfs pull.' if bad else 0)"

# Expose port 8000
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Start FastAPI server
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
