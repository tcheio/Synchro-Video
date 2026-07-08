"""Extract a uniformly-sampled, downscaled grayscale frame sequence for fingerprinting."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass

import numpy as np

from . import config
from .ffmpeg_utils import FFmpegTools


@dataclass
class FrameSequence:
    frames: np.ndarray       # (N, HASH_FRAME_SIZE, HASH_FRAME_SIZE) uint8
    timestamps: np.ndarray   # (N,) float64 seconds


def extract_hash_frames(
    tools: FFmpegTools,
    video_path: str,
    video_stream_index: int,
    sample_fps: float = config.SAMPLE_FPS,
) -> FrameSequence:
    size = config.HASH_FRAME_SIZE
    vf = f"fps={sample_fps},scale={size}:{size}:flags=area,format=gray"
    cmd = [
        tools.ffmpeg, "-v", "error",
        "-i", video_path,
        "-map", f"0:{video_stream_index}",
        "-vf", vf,
        "-f", "rawvideo", "-pix_fmt", "gray",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Échec de l'extraction de frames pour {video_path}: {proc.stderr.decode(errors='replace')}"
        )

    raw = proc.stdout
    frame_bytes = size * size
    n_frames = len(raw) // frame_bytes
    if n_frames == 0:
        raise RuntimeError(f"Aucune frame extraite depuis {video_path}")

    usable = raw[: n_frames * frame_bytes]
    frames = np.frombuffer(usable, dtype=np.uint8).reshape(n_frames, size, size).copy()
    timestamps = np.arange(n_frames, dtype=np.float64) / sample_fps
    return FrameSequence(frames=frames, timestamps=timestamps)
