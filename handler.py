"""
RunPod Serverless Handler for VEnhancer Video Enhancement.

This handler receives video enhancement requests, processes them using
the VEnhancer model, and returns the enhanced video URL.
"""

import os
import sys
import time
import logging
import tempfile
import shutil
import uuid
from typing import Dict, Any, Optional

import runpod

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("venhancer-handler")

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from src.storage import R2Storage, download_video
from src.venhancer_wrapper import get_model, VEnhancerModel

# ============================================================================
# Model Initialization (outside handler for warm workers)
# ============================================================================

# Initialize model at startup for faster inference on warm workers
MODEL_VERSION = os.environ.get("VENHANCER_VERSION", "v2")
MODEL_PATH = os.environ.get("VENHANCER_MODEL_PATH", None)

logger.info(f"Initializing VEnhancer model (version: {MODEL_VERSION})...")
try:
    model = get_model(version=MODEL_VERSION, model_path=MODEL_PATH)
    logger.info("VEnhancer model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load model at startup: {e}")
    model = None

# Initialize R2 storage client
try:
    storage = R2Storage()
    logger.info("R2 storage client initialized")
except Exception as e:
    logger.warning(f"R2 storage not configured: {e}")
    storage = None


# ============================================================================
# Input Validation
# ============================================================================


def validate_input(job_input: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate and normalize input parameters.

    Args:
        job_input: Raw input from the job request

    Returns:
        Validated and normalized parameters

    Raises:
        ValueError: If required parameters are missing or invalid
    """
    # Required parameters
    if "video_url" not in job_input:
        raise ValueError("Missing required parameter: 'video_url'")

    video_url = job_input["video_url"]
    if not isinstance(video_url, str) or not video_url.startswith(
        ("http://", "https://")
    ):
        raise ValueError("'video_url' must be a valid HTTP/HTTPS URL")

    # Optional parameters with defaults
    params = {
        "video_url": video_url,
        "prompt": str(job_input.get("prompt", "a good video")),
        "up_scale": float(job_input.get("up_scale", 4.0)),
        "target_fps": int(job_input.get("target_fps", 24)),
        "noise_aug": int(job_input.get("noise_aug", 250)),
        "solver_mode": str(job_input.get("solver_mode", "fast")),
        "steps": int(job_input.get("steps", 15)),
        "guide_scale": float(job_input.get("guide_scale", 7.5)),
        "s_cond": float(job_input.get("s_cond", 8.0)),
        "seed": int(job_input.get("seed", 666)),
        "output_key": job_input.get("output_key", None),
        "output_bucket": job_input.get("output_bucket", None),
    }

    # Validate ranges
    if not 1.0 <= params["up_scale"] <= 8.0:
        raise ValueError("'up_scale' must be between 1.0 and 8.0")

    if not 0 <= params["noise_aug"] <= 300:
        raise ValueError("'noise_aug' must be between 0 and 300")

    if params["solver_mode"] not in ("fast", "normal"):
        raise ValueError("'solver_mode' must be 'fast' or 'normal'")

    if params["target_fps"] < 1:
        raise ValueError("'target_fps' must be positive")

    return params


# ============================================================================
# Main Handler
# ============================================================================


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    """
    RunPod serverless handler for video enhancement.

    Expected input:
    {
        "input": {
            "video_url": "https://...",           # Required: URL to input video
            "prompt": "description of video",     # Optional: Text prompt
            "up_scale": 4.0,                      # Optional: Upscale factor (1-8)
            "target_fps": 24,                     # Optional: Target FPS
            "noise_aug": 250,                     # Optional: Noise level (0-300)
            "solver_mode": "fast",                # Optional: "fast" or "normal"
            "steps": 15,                          # Optional: Diffusion steps
            "guide_scale": 7.5,                   # Optional: Guidance scale
            "s_cond": 8.0,                        # Optional: Scale conditioning
            "seed": 666,                          # Optional: Random seed
            "output_key": "path/to/output.mp4",   # Optional: R2 output key
            "output_bucket": "bucket-name"        # Optional: R2 bucket name
        }
    }

    Returns:
    {
        "output_url": "https://...",              # Presigned URL to download result
        "expires_in": 3600,                       # URL expiry in seconds
        "metadata": {
            "input_resolution": [480, 720],       # [height, width]
            "output_resolution": [1920, 2880],    # [height, width]
            "input_fps": 8,
            "output_fps": 24,
            "input_frames": 32,
            "output_frames": 96,
            "processing_time_seconds": 45.2
        }
    }
    """
    global model, storage

    job_id = job.get("id", "unknown")
    job_input = job.get("input", {})

    logger.info(f"Processing job {job_id}")
    start_time = time.time()

    # Create temp directory for this job
    temp_dir = tempfile.mkdtemp(prefix=f"venhancer_{job_id}_")

    try:
        # Validate input
        runpod.serverless.progress_update(job, "Validating input...")
        params = validate_input(job_input)
        logger.info(f"Validated parameters: {params}")

        # Ensure model is loaded
        if model is None:
            runpod.serverless.progress_update(job, "Loading model...")
            model = get_model(version=MODEL_VERSION, model_path=MODEL_PATH)

        # Ensure storage is configured
        if storage is None:
            storage = R2Storage()

        # Download input video (use R2 client for authenticated downloads)
        runpod.serverless.progress_update(job, "Downloading input video...")
        input_path = os.path.join(temp_dir, "input.mp4")
        download_video(
            params["video_url"],
            input_path,
            r2_client=storage._client,
            r2_endpoint_url=storage.endpoint_url,
            r2_bucket=storage.bucket_name,
        )
        logger.info(f"Downloaded input video to {input_path}")

        # Prepare output path
        output_path = os.path.join(temp_dir, "output.mp4")

        # Run enhancement
        runpod.serverless.progress_update(job, "Enhancing video...")
        logger.info("Starting video enhancement...")

        result = model.enhance(
            input_path=input_path,
            output_path=output_path,
            prompt=params["prompt"],
            up_scale=params["up_scale"],
            target_fps=params["target_fps"],
            noise_aug=params["noise_aug"],
            solver_mode=params["solver_mode"],
            steps=params["steps"],
            guide_scale=params["guide_scale"],
            s_cond=params["s_cond"],
            seed=params["seed"],
        )

        logger.info(f"Enhancement complete: {result}")

        # Generate output key if not specified
        output_key = params["output_key"]
        if output_key is None:
            # Generate unique key based on job ID
            output_key = f"enhanced/{job_id}/{uuid.uuid4().hex}.mp4"

        output_bucket = params["output_bucket"]

        # Upload to R2
        runpod.serverless.progress_update(job, "Uploading result...")
        storage.upload_file(
            local_path=result.output_path,
            key=output_key,
            bucket=output_bucket,
        )
        logger.info(f"Uploaded result to {output_key}")

        # Generate presigned URL
        presigned_url = storage.generate_presigned_url(
            key=output_key,
            bucket=output_bucket,
        )

        processing_time = time.time() - start_time
        logger.info(f"Job {job_id} completed in {processing_time:.2f}s")

        return {
            "output_url": presigned_url,
            "expires_in": storage.presigned_url_expiry,
            "output_key": output_key,
            "metadata": {
                "input_resolution": list(result.input_resolution),
                "output_resolution": list(result.output_resolution),
                "input_fps": result.input_fps,
                "output_fps": result.output_fps,
                "input_frames": result.input_frames,
                "output_frames": result.output_frames,
                "processing_time_seconds": round(processing_time, 2),
            },
        }

    except ValueError as e:
        # Input validation errors
        logger.error(f"Validation error: {e}")
        return {"error": str(e)}

    except Exception as e:
        # Unexpected errors
        logger.exception(f"Error processing job {job_id}: {e}")
        return {"error": f"Processing failed: {str(e)}"}

    finally:
        # Cleanup temp directory
        try:
            shutil.rmtree(temp_dir, ignore_errors=True)
            logger.info(f"Cleaned up temp directory: {temp_dir}")
        except Exception as e:
            logger.warning(f"Failed to cleanup temp dir: {e}")


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    logger.info("Starting VEnhancer RunPod Serverless handler...")
    runpod.serverless.start({"handler": handler})
