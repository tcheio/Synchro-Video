"""ffprobe wrapper producing structured video/audio stream info."""
from __future__ import annotations

import json
from dataclasses import dataclass

from . import ffmpeg_utils
from .ffmpeg_utils import FFmpegTools


@dataclass
class VideoInfo:
    path: str
    duration: float
    video_stream_index: int
    width: int
    height: int
    frame_rate: float
    codec_name: str
    audio_stream_index: int
    audio_codec: str
    audio_sample_rate: int
    audio_channels: int


def _parse_frame_rate(rate_str: str) -> float:
    if "/" in rate_str:
        num, den = rate_str.split("/")
        den = float(den)
        return float(num) / den if den else 0.0
    return float(rate_str)


def probe(tools: FFmpegTools, path: str) -> VideoInfo:
    cmd = [
        tools.ffprobe, "-v", "error",
        "-print_format", "json",
        "-show_format", "-show_streams",
        path,
    ]
    proc = ffmpeg_utils.run(cmd)
    data = json.loads(proc.stdout)

    video_stream = None
    audio_stream = None
    for stream in data["streams"]:
        if stream["codec_type"] == "video":
            if stream.get("disposition", {}).get("attached_pic", 0) == 1:
                continue  # e.g. embedded cover art, not real video content
            if video_stream is None:
                video_stream = stream
        elif stream["codec_type"] == "audio" and audio_stream is None:
            audio_stream = stream

    if video_stream is None:
        raise RuntimeError(f"Aucun flux vidéo exploitable trouvé dans {path}")
    if audio_stream is None:
        raise RuntimeError(f"Aucun flux audio trouvé dans {path}")

    return VideoInfo(
        path=path,
        duration=float(data["format"]["duration"]),
        video_stream_index=int(video_stream["index"]),
        width=int(video_stream["width"]),
        height=int(video_stream["height"]),
        frame_rate=_parse_frame_rate(video_stream["r_frame_rate"]),
        codec_name=video_stream["codec_name"],
        audio_stream_index=int(audio_stream["index"]),
        audio_codec=audio_stream["codec_name"],
        audio_sample_rate=int(audio_stream["sample_rate"]),
        audio_channels=int(audio_stream["channels"]),
    )
