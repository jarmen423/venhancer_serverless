# ============================================================================
# VEnhancer RunPod Serverless - Dockerfile
# ============================================================================
# This Dockerfile creates a container image for running VEnhancer video
# enhancement as a RunPod serverless endpoint.
#
# The model weights are baked into the image for faster cold starts.
# ============================================================================

# Base image with PyTorch, CUDA, and Python 3.10
FROM runpod/pytorch:2.0.1-py3.10-cuda11.8.0-devel-ubuntu22.04

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive

# Set working directory
WORKDIR /app

# ============================================================================
# System Dependencies
# ============================================================================

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsm6 \
    libxext6 \
    libgl1-mesa-glx \
    libglib2.0-0 \
    git \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# ============================================================================
# Python Dependencies
# ============================================================================

# Copy requirements first for better caching
COPY requirements.txt /app/requirements.txt

# Install Python dependencies
# Note: torch is already in the base image, so we skip it in requirements
RUN pip install --no-cache-dir -r requirements.txt

# ============================================================================
# Model Weights (Baked into image for faster cold starts)
# ============================================================================

# Create checkpoint directory
RUN mkdir -p /app/ckpts

# Download VEnhancer v2 model weights
RUN python -c "\
from huggingface_hub import hf_hub_download; \
hf_hub_download('jwhejwhe/VEnhancer', 'venhancer_v2.pt', local_dir='/app/ckpts')"

# Download VEnhancer v1 model weights (optional, for flexibility)
RUN python -c "\
from huggingface_hub import hf_hub_download; \
hf_hub_download('jwhejwhe/VEnhancer', 'venhancer_paper.pt', local_dir='/app/ckpts')"

# Pre-download and cache the SVD VAE model (used by VEnhancer)
RUN python -c "\
from diffusers import AutoencoderKLTemporalDecoder; \
AutoencoderKLTemporalDecoder.from_pretrained(\
    'stabilityai/stable-video-diffusion-img2vid', \
    subfolder='vae', \
    variant='fp16'\
)"

# Pre-download OpenCLIP model weights
RUN python -c "\
import open_clip; \
open_clip.create_model_and_transforms('ViT-H-14', pretrained='laion2b_s32b_b79k')"

# ============================================================================
# Application Code
# ============================================================================

# Copy VEnhancer source code
COPY VEnhancer/ /app/VEnhancer/

# Copy handler and source modules
COPY src/ /app/src/
COPY handler.py /app/handler.py

# ============================================================================
# Environment Configuration
# ============================================================================

# Default environment variables (can be overridden at runtime)
ENV VENHANCER_VERSION="v2" \
    VENHANCER_MODEL_PATH="/app/ckpts/venhancer_v2.pt" \
    HF_HOME="/app/.cache/huggingface" \
    TRANSFORMERS_CACHE="/app/.cache/huggingface" \
    TORCH_HOME="/app/.cache/torch" \
    PYTHONPATH="/app:/app/VEnhancer:${PYTHONPATH}"

# ============================================================================
# Health Check & Entry Point
# ============================================================================

# Verify the setup
RUN python -c "import runpod; print('RunPod SDK loaded')"
RUN python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

# Start the serverless handler
CMD ["python", "-u", "handler.py"]
