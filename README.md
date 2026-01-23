# VEnhancer RunPod Serverless Endpoint

A RunPod serverless endpoint for enhancing videos using the [VEnhancer](https://github.com/Vchitect/VEnhancer) model. VEnhancer provides spatial super-resolution, temporal super-resolution (frame interpolation), and video refinement in one model.

## Features

- **Spatial Super-Resolution**: Upscale videos up to 8x (recommended 3-4x)
- **Temporal Super-Resolution**: Frame interpolation up to 8x
- **Video Refinement**: Reduce artifacts and improve quality
- **Cloudflare R2 Integration**: Upload/download videos via S3-compatible storage
- **Configurable Parameters**: Customize enhancement per request
- **Presigned URLs**: Secure, time-limited access to outputs

## Architecture

```
Request -> Download from R2 -> VEnhancer Enhancement -> Upload to R2 -> Return Presigned URL
```

## Quick Start

### 1. Build Docker Image

```bash
docker build -t your-dockerhub/venhancer-serverless:latest .
docker push your-dockerhub/venhancer-serverless:latest
```

### 2. Create RunPod Endpoint

1. Go to [RunPod Console](https://console.runpod.io)
2. Create a new Serverless Endpoint
3. Configure:
   - **Container Image**: `your-dockerhub/venhancer-serverless:latest`
   - **GPU**: A100 80GB (required for single-GPU inference)
   - **Environment Variables**: See [Configuration](#configuration)

### 3. Send a Request

```bash
curl -X POST https://api.runpod.ai/v2/YOUR_ENDPOINT_ID/run \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "input": {
      "video_url": "https://your-bucket.r2.cloudflarestorage.com/input.mp4",
      "prompt": "A cinematic scene with detailed textures",
      "up_scale": 4,
      "target_fps": 24,
      "noise_aug": 250
    }
  }'
```

```bash
curl -X POST https://api.runpod.ai/v2/kon224m4xicgaz/run \
    -H 'Content-Type: application/json' \
    -H 'Authorization: Bearer $RUNPOD_API_KEY' \
    -d '{"input": {
          "video_url": "https://d1b7434a57ef02507a45e4f50b746827.r2.cloudflarestorage.com/runpod/turn_table.mp4",
          "up_scale": 4,
          "target_fps": 30,
          "noise_aug": 250,
          "solver_mode: "fast"
          }
        }'
```
```powershell
Invoke-RestMethod -Uri "https://api.runpod.ai/v2/kon224m4xicgaz/run" -Method POST -Headers @{"Content-Type"="application/json";"Authorization"="Bearer $env:RUNPOD_API_KEY"} -Body '{"input":{"video_url":"https://d1b7434a57ef02507a45e4f50b746827.r2.cloudflarestorage.com/runpod/turn_table.mp4","up_scale":4,"target_fps":30,"noise_aug":250,"solver_mode":"fast"}}'
```

## Configuration

### Environment Variables

Set these in your RunPod endpoint configuration:

| Variable | Required | Description |
|----------|----------|-------------|
| `R2_ENDPOINT_URL` | Yes | R2 endpoint (e.g., `https://<account_id>.r2.cloudflarestorage.com`) |
| `R2_ACCESS_KEY_ID` | Yes | R2 access key |
| `R2_SECRET_ACCESS_KEY` | Yes | R2 secret key |
| `R2_BUCKET_NAME` | Yes | Default bucket for outputs |
| `R2_PUBLIC_DOMAIN` | No | Custom domain for presigned URLs |
| `PRESIGNED_URL_EXPIRY` | No | URL expiry in seconds (default: 3600) |
| `VENHANCER_VERSION` | No | Model version: `v1` or `v2` (default: `v2`) |

### Request Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `video_url` | string | **required** | URL to input video |
| `prompt` | string | "a good video" | Text description of video content |
| `up_scale` | float | 4.0 | Spatial upscale factor (1-8) |
| `target_fps` | int | 24 | Target frames per second |
| `noise_aug` | int | 250 | Noise level for refinement (0-300) |
| `solver_mode` | string | "fast" | `fast` (15 steps) or `normal` |
| `steps` | int | 15 | Diffusion steps (if solver_mode=normal) |
| `guide_scale` | float | 7.5 | Classifier-free guidance scale |
| `s_cond` | float | 8.0 | Scale conditioning factor |
| `seed` | int | 666 | Random seed for reproducibility |
| `output_key` | string | auto | R2 key for output file |
| `output_bucket` | string | default | R2 bucket for output |

### Response Format

```json
{
  "output_url": "https://...",
  "expires_in": 3600,
  "output_key": "enhanced/job-id/abc123.mp4",
  "metadata": {
    "input_resolution": [480, 720],
    "output_resolution": [1920, 2880],
    "input_fps": 8,
    "output_fps": 24,
    "input_frames": 32,
    "output_frames": 96,
    "processing_time_seconds": 45.2
  }
}
```

## Model Versions

| Version | Description | Best For |
|---------|-------------|----------|
| `v1` | More creative, stronger refinement | Artistic enhancement |
| `v2` | Better texture details, identity preservation | Profile videos, faces |

## Local Testing

```bash
# Create test_input.json with your parameters
python handler.py --test_input test_input.json
```

## Hardware Requirements

- **GPU**: NVIDIA A100 80GB (minimum for single-GPU inference)
- **Memory**: 80GB+ GPU VRAM
- **Storage**: ~20GB for Docker image with baked models

## Project Structure

```
venhancer_serverless/
├── handler.py              # RunPod serverless handler
├── Dockerfile              # Container build configuration
├── requirements.txt        # Python dependencies
├── src/
│   ├── __init__.py
│   ├── storage.py          # R2 upload/download utilities
│   └── venhancer_wrapper.py # VEnhancer model interface
├── VEnhancer/              # VEnhancer source code
├── test_input.json         # Local testing input
├── .env.example            # Environment variable template
└── .dockerignore           # Docker build exclusions
```

## Acknowledgements

- [VEnhancer](https://github.com/Vchitect/VEnhancer) by Vchitect
- [RunPod](https://runpod.io) for serverless GPU infrastructure

## Local Scripting
`upscale.py`
Usage:
# Opens tkinter file picker
python upscale.py
# Specify file directly
python upscale.py --file video.mp4
# Use existing R2 URL
python upscale.py --url "https://...r2.cloudflarestorage.com/bucket/file.mp4"
# With custom settings
python upscale.py --file video.mp4 --scale 4 --fps 60 --noise 200
# Just get URL, don't download
python upscale.py --file video.mp4 --no-download
CLI Flags:
| Flag | Default | Description |
|------|---------|-------------|
| --file, -f | - | Local video file path |
| --url, -u | - | Existing R2 video URL |
| --scale, -s | 4.0 | Upscale factor (1-8) |
| --fps | 30 | Target FPS |
| --noise | 250 | Noise augmentation (0-300) |
| --solver | fast | fast (15 steps) or normal |
| --prompt, -p | - | Optional text prompt |
| --output, -o | auto | Output file path |
| --no-download | false | Just print URL, don't download |
3. Updated .env.example
Added RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID documentation.
---
To Test Locally
# Install dependencies for the client script
pip install requests boto3 python-dotenv
# Run with file picker
python upscale.py
# Or with a file
python upscale.py --file "C:\path\to\video.mp4"
---

## License

This project wraps the VEnhancer model. See the [VEnhancer repository](https://github.com/Vchitect/VEnhancer) for model licensing terms.
