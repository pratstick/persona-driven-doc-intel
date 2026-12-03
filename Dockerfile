FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Shared libraries needed by OpenCV (pulled in by Ultralytics)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch first: avoids pulling multi-GB CUDA wheels into the image
RUN pip install torch==2.14.1 torchvision==0.29.1 \
        --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY models/ ./models/
COPY process_pdfs_1b.py app.py ./
COPY samples/ ./samples/

# Fail the build if the weights are Git LFS pointers (clone without `git lfs pull`);
# download the embedding model only if it is genuinely missing.
RUN python -c "import process_pdfs_1b as p; p.ensure_models(download_missing=True)"

# Default: run the challenge pipeline on the mounted input/output folders.
CMD ["python", "process_pdfs_1b.py", "/app/input/input.json", "/app/output"]
