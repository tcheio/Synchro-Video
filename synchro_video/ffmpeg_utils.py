"""Locate and invoke the ffmpeg/ffprobe binaries."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

_ENV_VAR = "SYNCHRO_VIDEO_FFMPEG_DIR"

# Last-resort fallback: the winget install path used to set up this machine.
_FALLBACK_DIRS = [
    r"C:\Users\thoma\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe"
    r"\ffmpeg-8.1.2-full_build\bin",
]


@dataclass(frozen=True)
class FFmpegTools:
    ffmpeg: str
    ffprobe: str


def resolve_ffmpeg(ffmpeg_dir: str | None = None) -> FFmpegTools:
    """Resolve ffmpeg/ffprobe via, in order: explicit dir, env var, PATH, known fallback install dirs."""
    candidate_dirs = []
    if ffmpeg_dir:
        candidate_dirs.append(ffmpeg_dir)
    env_dir = os.environ.get(_ENV_VAR)
    if env_dir:
        candidate_dirs.append(env_dir)

    for d in candidate_dirs:
        tools = _tools_in_dir(d)
        if tools:
            return tools

    on_path_ffmpeg = shutil.which("ffmpeg")
    on_path_ffprobe = shutil.which("ffprobe")
    if on_path_ffmpeg and on_path_ffprobe:
        return FFmpegTools(ffmpeg=on_path_ffmpeg, ffprobe=on_path_ffprobe)

    for d in _FALLBACK_DIRS:
        tools = _tools_in_dir(d)
        if tools:
            return tools

    raise RuntimeError(
        "ffmpeg/ffprobe introuvables. Passez --ffmpeg-dir, definissez la variable "
        f"d'environnement {_ENV_VAR}, ou ajoutez-les au PATH."
    )


def _tools_in_dir(directory: str) -> FFmpegTools | None:
    ffmpeg_path = os.path.join(directory, "ffmpeg.exe")
    ffprobe_path = os.path.join(directory, "ffprobe.exe")
    if os.path.isfile(ffmpeg_path) and os.path.isfile(ffprobe_path):
        return FFmpegTools(ffmpeg=ffmpeg_path, ffprobe=ffprobe_path)
    return None


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    """Run a subprocess, raising a RuntimeError with captured stderr on failure."""
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.decode(errors='replace')}"
        )
    return proc
