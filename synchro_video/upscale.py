"""AI upscale of the EN source video to a genuinely higher-quality 1080p master,
using Real-ESRGAN (ncnn-vulkan, anime-tuned model) instead of a plain resize filter.

Frames are extracted once, in a single sequential ffmpeg pass (no repeated
seeking, so frame timing stays exact — this matters because the resulting
file is meant to be used as a drop-in --en replacement for align/render,
which locate content in it by timestamp). Processing then proceeds in
bounded-size chunks (extract already done, so this is just upscale + encode
+ cleanup per chunk) so peak disk usage never holds the whole episode's
upscaled frames at once — the upscaled frames are ~4x the pixel count of the
source per frame. Chunks are re-encoded and losslessly concatenated (same
pattern as render.py), then muxed against the full original EN audio.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Callable

from . import config
from .ffmpeg_utils import FFmpegTools
from .probe import probe


@dataclass(frozen=True)
class UpscaleTools:
    exe: str
    models_dir: str


def _bundled_dir() -> str:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(repo_root, "tools", "realesrgan-ncnn-vulkan")


def _tools_in_dir(directory: str) -> UpscaleTools | None:
    exe_path = os.path.join(directory, "realesrgan-ncnn-vulkan.exe")
    models_dir = os.path.join(directory, "models")
    if os.path.isfile(exe_path) and os.path.isdir(models_dir):
        return UpscaleTools(exe=exe_path, models_dir=models_dir)
    return None


def resolve_realesrgan(realesrgan_dir: str | None = None) -> UpscaleTools:
    """Resolve realesrgan-ncnn-vulkan.exe + its models dir, in order: explicit
    dir, env var, PATH, the copy bundled in this repo's tools/ folder."""
    candidate_dirs = []
    if realesrgan_dir:
        candidate_dirs.append(realesrgan_dir)
    env_dir = os.environ.get("SYNCHRO_VIDEO_REALESRGAN_DIR")
    if env_dir:
        candidate_dirs.append(env_dir)

    for d in candidate_dirs:
        tools = _tools_in_dir(d)
        if tools:
            return tools

    on_path = shutil.which("realesrgan-ncnn-vulkan")
    if on_path:
        tools = _tools_in_dir(os.path.dirname(on_path))
        if tools:
            return tools

    tools = _tools_in_dir(_bundled_dir())
    if tools:
        return tools

    raise RuntimeError(
        "realesrgan-ncnn-vulkan.exe (+ dossier models/) introuvable. Passez --realesrgan-dir, "
        "definissez SYNCHRO_VIDEO_REALESRGAN_DIR, ou installez-le dans tools/realesrgan-ncnn-vulkan/ "
        "(voir README)."
    )


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"Commande échouée: {' '.join(cmd)}\n{proc.stderr.decode(errors='replace')}")


def upscale_video(
    tools: UpscaleTools,
    ffmpeg_tools: FFmpegTools,
    in_path: str,
    out_path: str,
    work_dir: str,
    target_width: int = 1920,
    target_height: int = 1080,
    model: str = config.UPSCALE_MODEL,
    scale: int = config.UPSCALE_SCALE,
    chunk_frames: int = config.UPSCALE_CHUNK_FRAMES,
    progress_cb: Callable[[int, int], None] | None = None,
) -> None:
    """Produce out_path: an AI-upscaled copy of in_path at target_width x
    target_height, with the original audio untouched. progress_cb(done_frames,
    total_frames), if given, is called once per chunk."""
    os.makedirs(work_dir, exist_ok=True)
    info = probe(ffmpeg_tools, in_path)

    all_frames_dir = os.path.join(work_dir, "frames_all")
    os.makedirs(all_frames_dir, exist_ok=True)
    _run([
        ffmpeg_tools.ffmpeg, "-v", "error", "-y",
        "-i", in_path,
        "-map", f"0:{info.video_stream_index}",
        "-vsync", "0",
        os.path.join(all_frames_dir, "f%06d.png"),
    ])

    frame_files = sorted(os.listdir(all_frames_dir))
    total_frames = len(frame_files)
    if total_frames == 0:
        raise RuntimeError(f"Aucune frame extraite de {in_path}")

    chunk_in_dir = os.path.join(work_dir, "chunk_in")
    chunk_out_dir = os.path.join(work_dir, "chunk_out")
    chunks_video_dir = os.path.join(work_dir, "chunks")
    os.makedirs(chunks_video_dir, exist_ok=True)

    chunk_paths = []
    done = 0
    for chunk_idx, start in enumerate(range(0, total_frames, chunk_frames)):
        batch = frame_files[start:start + chunk_frames]

        os.makedirs(chunk_in_dir, exist_ok=True)
        os.makedirs(chunk_out_dir, exist_ok=True)
        for i, fname in enumerate(batch, start=1):
            shutil.move(os.path.join(all_frames_dir, fname), os.path.join(chunk_in_dir, f"f{i:06d}.png"))

        _run([
            tools.exe,
            "-i", chunk_in_dir,
            "-o", chunk_out_dir,
            "-n", model,
            "-s", str(scale),
            "-m", tools.models_dir,
        ])

        chunk_video_path = os.path.join(chunks_video_dir, f"chunk_{chunk_idx:05d}.mp4")
        _run([
            ffmpeg_tools.ffmpeg, "-v", "error", "-y",
            "-r", f"{info.frame_rate:.6f}",
            "-i", os.path.join(chunk_out_dir, "f%06d.png"),
            "-vf", f"scale={target_width}:{target_height}:flags=lanczos",
            "-c:v", "libx264", "-crf", str(config.UPSCALE_CRF), "-preset", config.RENDER_PRESET,
            "-pix_fmt", "yuv420p",
            chunk_video_path,
        ])
        chunk_paths.append(chunk_video_path)

        shutil.rmtree(chunk_in_dir, ignore_errors=True)
        shutil.rmtree(chunk_out_dir, ignore_errors=True)

        done += len(batch)
        if progress_cb:
            progress_cb(done, total_frames)

    shutil.rmtree(all_frames_dir, ignore_errors=True)

    concat_list_path = os.path.join(work_dir, "chunks.txt")
    with open(concat_list_path, "w", encoding="utf-8") as f:
        for p in chunk_paths:
            escaped = os.path.abspath(p).replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")

    concat_video_path = os.path.join(work_dir, "concat_video.mp4")
    _run([
        ffmpeg_tools.ffmpeg, "-v", "error", "-y",
        "-f", "concat", "-safe", "0",
        "-i", concat_list_path,
        "-c", "copy",
        concat_video_path,
    ])

    _run([
        ffmpeg_tools.ffmpeg, "-v", "error", "-y",
        "-i", concat_video_path,
        "-i", in_path,
        "-map", "0:v:0",
        "-map", f"1:{info.audio_stream_index}",
        "-c:v", "copy",
        "-c:a", "copy",
        out_path,
    ])


def cleanup_work_dir(work_dir: str) -> None:
    shutil.rmtree(work_dir, ignore_errors=True)
