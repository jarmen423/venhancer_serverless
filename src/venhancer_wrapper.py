"""
VEnhancer model wrapper for clean inference interface.

This module provides a clean wrapper around the VEnhancer model,
handling model loading, inference, and video I/O.
"""

import os
import sys
import logging
import tempfile
import subprocess
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass

import torch
import cv2
import numpy as np
from PIL import Image
from einops import rearrange
from easydict import EasyDict
from huggingface_hub import hf_hub_download
import torchvision.transforms.functional as transforms_F

# Add VEnhancer to path for imports
VENHANCER_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "VEnhancer")
if VENHANCER_PATH not in sys.path:
    sys.path.insert(0, VENHANCER_PATH)

from video_to_video.video_to_video_model import VideoToVideo
from video_to_video.utils.seed import setup_seed

logger = logging.getLogger(__name__)


@dataclass
class EnhancementResult:
    """Result of video enhancement."""

    output_path: str
    input_resolution: Tuple[int, int]  # (height, width)
    output_resolution: Tuple[int, int]  # (height, width)
    input_fps: float
    output_fps: float
    input_frames: int
    output_frames: int


class VEnhancerModel:
    """
    Wrapper for VEnhancer video enhancement model.

    This class handles model loading and provides a clean interface
    for video enhancement with configurable parameters.
    """

    # Model version to checkpoint filename mapping
    VERSION_MAP = {
        "v1": "venhancer_paper.pt",
        "v2": "venhancer_v2.pt",
    }

    # HuggingFace repo for model weights
    HF_REPO_ID = "jwhejwhe/VEnhancer"

    def __init__(
        self,
        version: str = "v2",
        model_path: Optional[str] = None,
        device: str = "cuda",
        ckpt_dir: str = "/app/ckpts",
    ):
        """
        Initialize the VEnhancer model.

        Args:
            version: Model version ("v1" or "v2")
            model_path: Direct path to model checkpoint (overrides version)
            device: Device to run inference on
            ckpt_dir: Directory for model checkpoints
        """
        self.version = version
        self.device = device
        self.ckpt_dir = ckpt_dir

        # Resolve model path
        if model_path:
            self.model_path = model_path
        else:
            self.model_path = self._ensure_model_downloaded(version)

        logger.info(f"Loading VEnhancer {version} from {self.model_path}")

        # Initialize model
        model_cfg = EasyDict(__name__="model_cfg")
        model_cfg.model_path = self.model_path

        self.model = VideoToVideo(model_cfg)

        logger.info("VEnhancer model loaded successfully")

    def _ensure_model_downloaded(self, version: str) -> str:
        """Ensure model checkpoint is downloaded."""
        if version not in self.VERSION_MAP:
            raise ValueError(f"Unknown version: {version}. Use 'v1' or 'v2'")

        filename = self.VERSION_MAP[version]
        local_path = os.path.join(self.ckpt_dir, filename)

        if os.path.exists(local_path):
            logger.info(f"Using cached model: {local_path}")
            return local_path

        logger.info(f"Downloading VEnhancer {version} checkpoint...")
        os.makedirs(self.ckpt_dir, exist_ok=True)

        hf_hub_download(
            repo_id=self.HF_REPO_ID,
            filename=filename,
            local_dir=self.ckpt_dir,
        )

        logger.info(f"Model downloaded to {local_path}")
        return local_path

    def enhance(
        self,
        input_path: str,
        output_path: Optional[str] = None,
        prompt: str = "a good video",
        up_scale: float = 4.0,
        target_fps: int = 24,
        noise_aug: int = 250,
        solver_mode: str = "fast",
        steps: int = 15,
        guide_scale: float = 7.5,
        s_cond: float = 8.0,
        seed: int = 666,
    ) -> EnhancementResult:
        """
        Enhance a video file.

        Args:
            input_path: Path to input video file
            output_path: Path for output video (auto-generated if not specified)
            prompt: Text prompt describing the video content
            up_scale: Spatial upscaling factor (1-8, recommended 3-4)
            target_fps: Target frames per second
            noise_aug: Noise augmentation level (0-300, higher = stronger refinement)
            solver_mode: Solver mode ("fast" for 15 steps, "normal" for custom steps)
            steps: Number of diffusion steps (only used if solver_mode="normal")
            guide_scale: Classifier-free guidance scale
            s_cond: Scale conditioning factor
            seed: Random seed for reproducibility

        Returns:
            EnhancementResult with output path and metadata
        """
        # Validate inputs
        up_scale = max(1.0, min(8.0, up_scale))
        noise_aug = max(0, min(300, noise_aug))

        if solver_mode == "fast":
            steps = 15

        # Generate output path if not specified
        if output_path is None:
            base_name = os.path.splitext(os.path.basename(input_path))[0]
            output_dir = tempfile.mkdtemp()
            output_path = os.path.join(output_dir, f"{base_name}_enhanced.mp4")

        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        logger.info(f"Enhancing video: {input_path}")
        logger.info(
            f"Parameters: up_scale={up_scale}, target_fps={target_fps}, "
            f"noise_aug={noise_aug}, solver_mode={solver_mode}, steps={steps}"
        )

        # Load input video
        input_frames, input_fps = self._load_video(input_path)
        in_f_num = len(input_frames)

        logger.info(f"Input: {in_f_num} frames at {input_fps} fps")

        # Calculate frame interpolation
        interp_f_num = max(round(target_fps / input_fps) - 1, 0)
        interp_f_num = min(interp_f_num, 8)
        actual_target_fps = input_fps * (interp_f_num + 1)

        logger.info(f"Frame interpolation: {interp_f_num} frames between keyframes")
        logger.info(f"Actual target FPS: {actual_target_fps}")

        # Preprocess frames
        video_data = self._preprocess_frames(input_frames)
        _, _, h, w = video_data.shape

        logger.info(f"Input resolution: {h}x{w}")

        # Calculate target resolution
        target_h, target_w = self._adjust_resolution(h, w, up_scale)
        logger.info(f"Target resolution: {target_h}x{target_w}")

        # Create mask conditioning
        mask_cond = self._make_mask_cond(in_f_num, interp_f_num)
        mask_cond = torch.Tensor(mask_cond).long()

        # Prepare caption with positive prompt suffix
        caption = prompt + self.model.positive_prompt

        # Prepare input data
        pre_data = {
            "video_data": video_data,
            "y": caption,
            "mask_cond": mask_cond,
            "s_cond": s_cond,
            "interp_f_num": interp_f_num,
            "target_res": (target_h, target_w),
            "t_hint": noise_aug,
        }

        # Set seed for reproducibility
        setup_seed(seed)

        # Run inference
        total_noise_levels = 900

        with torch.no_grad():
            data_tensor = self._collate_fn(pre_data, self.device)
            output = self.model.test(
                data_tensor,
                total_noise_levels,
                steps=steps,
                solver_mode=solver_mode,
                guide_scale=guide_scale,
                noise_aug=noise_aug,
            )

        # Convert output tensor to video frames
        output_frames = self._tensor_to_frames(output)

        # Calculate output frame count
        output_frame_count = len(output_frames)

        # Save output video
        self._save_video(output_frames, output_path, fps=actual_target_fps)

        logger.info(f"Enhanced video saved to: {output_path}")

        return EnhancementResult(
            output_path=output_path,
            input_resolution=(h, w),
            output_resolution=(target_h, target_w),
            input_fps=input_fps,
            output_fps=actual_target_fps,
            input_frames=in_f_num,
            output_frames=output_frame_count,
        )

    def _load_video(self, video_path: str) -> Tuple[list, float]:
        """Load video frames and fps."""
        capture = cv2.VideoCapture(video_path)
        fps = capture.get(cv2.CAP_PROP_FPS)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        frames = []
        while len(frames) < total_frames:
            ret, frame = capture.read()
            if not ret or frame is None:
                break
            frames.append(frame)

        capture.release()
        return frames, fps

    def _preprocess_frames(self, input_frames: list) -> torch.Tensor:
        """Preprocess video frames for model input."""
        out_frame_list = []
        for frame in input_frames:
            # Convert BGR to RGB
            frame = frame[:, :, ::-1]
            frame = Image.fromarray(frame.astype("uint8")).convert("RGB")
            frame = transforms_F.to_tensor(frame)
            out_frame_list.append(frame)

        out_frames = torch.stack(out_frame_list, dim=0)
        out_frames.clamp_(0, 1)

        # Normalize
        mean = out_frames.new_tensor([0.5, 0.5, 0.5]).view(-1)
        std = out_frames.new_tensor([0.5, 0.5, 0.5]).view(-1)
        out_frames.sub_(mean.view(1, -1, 1, 1)).div_(std.view(1, -1, 1, 1))

        return out_frames

    def _adjust_resolution(self, h: int, w: int, up_scale: float) -> Tuple[int, int]:
        """Calculate target resolution with limits."""
        # Minimum ~720p, maximum ~2K
        if h * w * up_scale * up_scale < 720 * 1280 * 1.5:
            up_s = np.sqrt(720 * 1280 * 1.5 / (h * w))
            target_h = int(up_s * h // 2 * 2)
            target_w = int(up_s * w // 2 * 2)
        elif h * w * up_scale * up_scale > 1152 * 2048:
            up_s = np.sqrt(1152 * 2048 / (h * w))
            target_h = int(up_s * h // 2 * 2)
            target_w = int(up_s * w // 2 * 2)
        else:
            target_h = int(up_scale * h // 2 * 2)
            target_w = int(up_scale * w // 2 * 2)

        return target_h, target_w

    def _make_mask_cond(self, in_f_num: int, interp_f_num: int) -> list:
        """Create mask conditioning for frame interpolation."""
        mask_cond = []
        interp_cond = [-1 for _ in range(interp_f_num)]
        for i in range(in_f_num):
            mask_cond.append(i)
            if i != in_f_num - 1:
                mask_cond += interp_cond
        return mask_cond

    def _collate_fn(self, data: Dict[str, Any], device: str) -> Dict[str, Any]:
        """Move data to device."""
        result = {}
        for k, v in data.items():
            if isinstance(v, torch.Tensor):
                result[k] = v.to(device)
            elif isinstance(v, (list, tuple)):
                if len(v) > 0 and isinstance(v[0], (int, float)):
                    result[k] = torch.tensor(v).to(device)
                else:
                    result[k] = v
            else:
                result[k] = v
        return result

    def _tensor_to_frames(self, video_tensor: torch.Tensor) -> list:
        """Convert output tensor to list of frames."""
        # Denormalize
        mean = torch.tensor([0.5, 0.5, 0.5], device=video_tensor.device).reshape(
            1, -1, 1, 1, 1
        )
        std = torch.tensor([0.5, 0.5, 0.5], device=video_tensor.device).reshape(
            1, -1, 1, 1, 1
        )
        video = video_tensor.mul_(std).add_(mean)
        video.clamp_(0, 1)
        video = video * 255.0

        # Rearrange from (B, C, F, H, W) to (B, F, H, W, C)
        images = rearrange(video, "b c f h w -> b f h w c")[0]

        return [img.cpu().numpy().astype("uint8") for img in images]

    def _save_video(self, frames: list, output_path: str, fps: float) -> None:
        """Save frames as video using ffmpeg."""
        temp_dir = tempfile.mkdtemp()

        try:
            # Save frames as images
            for idx, frame in enumerate(frames):
                frame_path = os.path.join(temp_dir, f"{idx:06d}.png")
                # Convert RGB to BGR for cv2
                cv2.imwrite(frame_path, frame[:, :, ::-1])

            # Use ffmpeg to create video
            cmd = [
                "ffmpeg",
                "-y",
                "-f",
                "image2",
                "-framerate",
                str(fps),
                "-i",
                os.path.join(temp_dir, "%06d.png"),
                "-vcodec",
                "libx264",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                output_path,
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                logger.error(f"FFmpeg error: {result.stderr}")
                raise RuntimeError(f"Failed to save video: {result.stderr}")

        finally:
            # Cleanup temp frames
            import shutil

            shutil.rmtree(temp_dir, ignore_errors=True)


# Global model instance for warm workers
_model_instance: Optional[VEnhancerModel] = None


def get_model(
    version: str = "v2",
    model_path: Optional[str] = None,
    force_reload: bool = False,
) -> VEnhancerModel:
    """
    Get or create the VEnhancer model instance.

    Uses singleton pattern to avoid reloading model on each request.

    Args:
        version: Model version to use
        model_path: Direct path to model checkpoint
        force_reload: Force model reload even if cached

    Returns:
        VEnhancerModel instance
    """
    global _model_instance

    if _model_instance is None or force_reload:
        _model_instance = VEnhancerModel(
            version=version,
            model_path=model_path,
        )

    return _model_instance
