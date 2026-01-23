#!/usr/bin/env python3
"""
VEnhancer Client Script

Upload a video to R2, submit to RunPod for enhancement, and download the result.

Usage:
    python upscale.py                           # Opens file picker
    python upscale.py --file video.mp4          # Direct file path
    python upscale.py --url "https://..."       # From existing R2 URL
    python upscale.py --file video.mp4 --fps 60 # With custom settings
"""

import argparse
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import requests

# Try to load .env file
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# Optional: boto3 for R2 uploads
try:
    import boto3
    from botocore.config import Config

    HAS_BOTO3 = True
except ImportError:
    HAS_BOTO3 = False
    print("Warning: boto3 not installed. Cannot upload local files to R2.")
    print("Install with: pip install boto3")


def get_env_or_error(name: str) -> str:
    """Get environment variable or exit with error."""
    value = os.environ.get(name)
    if not value:
        print(f"Error: {name} environment variable not set")
        print(f"Set it with: $env:{name} = 'your_value'  (PowerShell)")
        print(f"Or add to .env file")
        sys.exit(1)
    return value


def select_file_with_tkinter() -> Optional[str]:
    """Open a file picker dialog using tkinter."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        # Create a root window and hide it
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)  # Bring dialog to front

        # Open file dialog
        file_path = filedialog.askopenfilename(
            title="Select a video file to enhance",
            filetypes=[
                ("Video files", "*.mp4 *.mov *.avi *.mkv *.webm"),
                ("MP4 files", "*.mp4"),
                ("All files", "*.*"),
            ],
        )

        root.destroy()

        if file_path:
            return file_path
        return None

    except Exception as e:
        print(f"Error opening file picker: {e}")
        return None


def create_r2_client():
    """Create an R2 (S3-compatible) client."""
    if not HAS_BOTO3:
        print("Error: boto3 required for R2 uploads")
        sys.exit(1)

    endpoint_url = get_env_or_error("R2_ENDPOINT_URL")
    access_key = get_env_or_error("R2_ACCESS_KEY_ID")
    secret_key = get_env_or_error("R2_SECRET_ACCESS_KEY")

    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(signature_version="s3v4"),
    )


def upload_to_r2(file_path: str, r2_client, bucket: str) -> str:
    """
    Upload a local file to R2 and return the R2 URL.

    Returns the direct R2 URL (not presigned, since the handler will use credentials).
    """
    file_name = Path(file_path).name
    key = f"inputs/{uuid.uuid4().hex}_{file_name}"

    file_size = os.path.getsize(file_path)
    print(f"Uploading {file_name} ({file_size / 1024 / 1024:.1f} MB) to R2...")

    # Upload with progress for large files
    r2_client.upload_file(
        file_path,
        bucket,
        key,
        ExtraArgs={"ContentType": "video/mp4"},
    )

    # Construct the R2 URL
    endpoint_url = os.environ.get("R2_ENDPOINT_URL", "")
    # URL format: https://<account>.r2.cloudflarestorage.com/<bucket>/<key>
    r2_url = f"{endpoint_url}/{bucket}/{key}"

    print(f"Uploaded to: {key}")
    return r2_url


def submit_job(video_url: str, args) -> str:
    """Submit an enhancement job to RunPod and return the job ID."""
    api_key = get_env_or_error("RUNPOD_API_KEY")
    endpoint_id = get_env_or_error("RUNPOD_ENDPOINT_ID")

    url = f"https://api.runpod.ai/v2/{endpoint_id}/run"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "input": {
            "video_url": video_url,
            "up_scale": args.scale,
            "target_fps": args.fps,
            "noise_aug": args.noise,
            "solver_mode": args.solver,
        }
    }

    # Add optional prompt if provided
    if args.prompt:
        payload["input"]["prompt"] = args.prompt

    print(f"Submitting job to RunPod...")
    print(f"  Scale: {args.scale}x")
    print(f"  Target FPS: {args.fps}")
    print(f"  Noise: {args.noise}")
    print(f"  Solver: {args.solver}")

    response = requests.post(url, headers=headers, json=payload, timeout=30)
    response.raise_for_status()

    data = response.json()
    job_id = data.get("id")

    if not job_id:
        print(f"Error: No job ID in response: {data}")
        sys.exit(1)

    print(f"Job submitted: {job_id}")
    return job_id


def poll_job(job_id: str, poll_interval: int = 5) -> dict:
    """Poll for job completion and return the result."""
    api_key = get_env_or_error("RUNPOD_API_KEY")
    endpoint_id = get_env_or_error("RUNPOD_ENDPOINT_ID")

    url = f"https://api.runpod.ai/v2/{endpoint_id}/status/{job_id}"
    headers = {"Authorization": f"Bearer {api_key}"}

    print("Waiting for job to complete...")

    start_time = time.time()
    last_status = None

    while True:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()

        data = response.json()
        status = data.get("status")

        if status != last_status:
            elapsed = time.time() - start_time
            print(f"  [{elapsed:.0f}s] Status: {status}")
            last_status = status

        if status == "COMPLETED":
            return data.get("output", {})

        if status == "FAILED":
            error = data.get("error", "Unknown error")
            print(f"Job failed: {error}")
            sys.exit(1)

        if status == "CANCELLED":
            print("Job was cancelled")
            sys.exit(1)

        time.sleep(poll_interval)


def download_result(output_url: str, output_path: Optional[str] = None) -> str:
    """Download the enhanced video from the presigned URL."""
    if output_path is None:
        output_path = f"enhanced_{uuid.uuid4().hex[:8]}.mp4"

    print(f"Downloading enhanced video to {output_path}...")

    response = requests.get(output_url, stream=True, timeout=600)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    downloaded = 0

    with open(output_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total_size:
                    pct = (downloaded / total_size) * 100
                    print(f"\r  Progress: {pct:.1f}%", end="", flush=True)

    print()  # Newline after progress
    print(f"Downloaded: {output_path} ({downloaded / 1024 / 1024:.1f} MB)")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Enhance a video using VEnhancer on RunPod",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python upscale.py                           # Opens file picker
    python upscale.py --file video.mp4          # Specify file directly
    python upscale.py --url "https://..."       # Use existing R2 URL
    python upscale.py --file video.mp4 --fps 60 # Custom FPS
    python upscale.py --file video.mp4 --scale 2 --fps 30  # 2x upscale, 30fps

Environment variables required:
    RUNPOD_API_KEY      - Your RunPod API key
    RUNPOD_ENDPOINT_ID  - Your RunPod endpoint ID
    R2_ENDPOINT_URL     - Cloudflare R2 endpoint URL
    R2_ACCESS_KEY_ID    - R2 access key
    R2_SECRET_ACCESS_KEY - R2 secret key
    R2_BUCKET_NAME      - R2 bucket name
        """,
    )

    # Input source (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--file", "-f", type=str, help="Path to local video file")
    input_group.add_argument("--url", "-u", type=str, help="URL to video already in R2")

    # Enhancement parameters
    parser.add_argument(
        "--scale",
        "-s",
        type=float,
        default=4.0,
        help="Upscale factor (default: 4.0, range: 1-8)",
    )
    parser.add_argument("--fps", type=int, default=30, help="Target FPS (default: 30)")
    parser.add_argument(
        "--noise",
        type=int,
        default=250,
        help="Noise augmentation level (default: 250, range: 0-300)",
    )
    parser.add_argument(
        "--solver",
        type=str,
        choices=["fast", "normal"],
        default="fast",
        help="Solver mode: fast (15 steps) or normal (default: fast)",
    )
    parser.add_argument(
        "--prompt",
        "-p",
        type=str,
        default=None,
        help="Optional text prompt describing the video",
    )

    # Output options
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output file path (default: enhanced_<uuid>.mp4)",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Don't download the result, just print the URL",
    )

    args = parser.parse_args()

    # Determine video source
    video_url = None

    if args.url:
        # User provided a URL directly
        video_url = args.url
        print(f"Using provided URL: {video_url}")

    elif args.file:
        # User provided a file path
        if not os.path.exists(args.file):
            print(f"Error: File not found: {args.file}")
            sys.exit(1)

        # Upload to R2
        bucket = get_env_or_error("R2_BUCKET_NAME")
        r2_client = create_r2_client()
        video_url = upload_to_r2(args.file, r2_client, bucket)

    else:
        # No input specified, open file picker
        print("No input specified. Opening file picker...")
        file_path = select_file_with_tkinter()

        if not file_path:
            print("No file selected. Exiting.")
            sys.exit(0)

        print(f"Selected: {file_path}")

        # Upload to R2
        bucket = get_env_or_error("R2_BUCKET_NAME")
        r2_client = create_r2_client()
        video_url = upload_to_r2(file_path, r2_client, bucket)

    # Submit job
    job_id = submit_job(video_url, args)

    # Poll for completion
    result = poll_job(job_id)

    # Get output URL
    output_url = result.get("output_url")
    if not output_url:
        print(f"Error: No output URL in result: {result}")
        sys.exit(1)

    # Print metadata
    metadata = result.get("metadata", {})
    if metadata:
        print("\nEnhancement complete!")
        print(f"  Input:  {metadata.get('input_resolution', 'N/A')}")
        print(f"  Output: {metadata.get('output_resolution', 'N/A')}")
        print(
            f"  FPS:    {metadata.get('input_fps', 'N/A')} -> {metadata.get('output_fps', 'N/A')}"
        )
        print(f"  Time:   {metadata.get('processing_time_seconds', 'N/A')}s")

    print(f"\nOutput URL (expires in {result.get('expires_in', 3600)}s):")
    print(output_url)

    # Download if requested
    if not args.no_download:
        print()
        download_result(output_url, args.output)

    print("\nDone!")


if __name__ == "__main__":
    main()
