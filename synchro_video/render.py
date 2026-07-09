"""Render the final EN-video + FR-audio synchronized output from an EDL.

Each segment is re-encoded individually at final delivery quality (accurate
seek, so cuts land exactly where the EDL says rather than snapping to the
nearest keyframe), then stitched with the concat demuxer (valid/lossless
since every segment shares identical codec parameters by construction). The
reconstructed video-only stream is finally muxed against the FR audio track.

By default no segment of the EDL drops audio: the FULL, untouched FR audio
track is copied (`-c:a copy`), no `-shortest`, no trimming of any kind. The
only exception is explicit `"cut"` segments (a manual EDL edit, never emitted
by build_segments): both the EN filler and the FR audio for that time range
are dropped, and the FR audio is stream-copy-trimmed to match.
"""
from __future__ import annotations

import os
import shutil
import subprocess

from . import config
from .edl import Segment
from .ffmpeg_utils import FFmpegTools
from .probe import VideoInfo, probe


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"Commande ffmpeg échouée: {' '.join(cmd)}\n{proc.stderr.decode(errors='replace')}")


def _encode_match_segment(tools: FFmpegTools, en_path: str, en_info: VideoInfo, seg: Segment, out_path: str) -> None:
    en_duration = seg.en_end - seg.en_start
    cmd = [
        tools.ffmpeg, "-v", "error", "-y",
        "-ss", f"{seg.en_start:.3f}",
        "-t", f"{en_duration:.3f}",
        "-i", en_path,
        "-map", f"0:{en_info.video_stream_index}",
    ]
    if abs(seg.factor - 1.0) > 1e-9:
        cmd += ["-vf", f"setpts=PTS*{seg.factor:.10f}"]
    cmd += [
        "-r", f"{en_info.frame_rate:.6f}",
        "-t", f"{seg.fr_duration:.3f}",
        "-an",
        "-c:v", "libx264", "-crf", str(config.RENDER_CRF), "-preset", config.RENDER_PRESET,
        "-pix_fmt", "yuv420p",
        "-s", f"{en_info.width}x{en_info.height}",
        out_path,
    ]
    _run(cmd)


def _encode_freeze_segment(tools: FFmpegTools, en_path: str, en_info: VideoInfo, seg: Segment, out_path: str, work_dir: str, idx: int) -> None:
    still_path = os.path.join(work_dir, f"freeze_{idx:04d}.png")
    cmd = [
        tools.ffmpeg, "-v", "error", "-y",
        "-ss", f"{max(0.0, seg.freeze_source_time):.3f}",
        "-i", en_path,
        "-map", f"0:{en_info.video_stream_index}",
        "-frames:v", "1",
        still_path,
    ]
    _run(cmd)

    cmd = [
        tools.ffmpeg, "-v", "error", "-y",
        "-loop", "1",
        "-i", still_path,
        "-t", f"{seg.fr_duration:.3f}",
        "-r", f"{en_info.frame_rate:.6f}",
        "-c:v", "libx264", "-crf", str(config.RENDER_CRF), "-preset", config.RENDER_PRESET,
        "-pix_fmt", "yuv420p",
        "-s", f"{en_info.width}x{en_info.height}",
        out_path,
    ]
    _run(cmd)


def _extract_audio_range(tools: FFmpegTools, fr_path: str, fr_info: VideoInfo, start: float, end: float, out_path: str) -> None:
    cmd = [
        tools.ffmpeg, "-v", "error", "-y",
        "-i", fr_path,
        "-ss", f"{start:.3f}",
        "-to", f"{end:.3f}",
        "-map", f"0:{fr_info.audio_stream_index}",
        "-c:a", "copy",
        out_path,
    ]
    _run(cmd)


def _build_cut_audio(tools: FFmpegTools, segments: list[Segment], fr_path: str, fr_info: VideoInfo, work_dir: str) -> str:
    """Concatenate the FR audio for every non-"cut" fr range, dropping "cut" ranges entirely.

    Segments tile the FR timeline contiguously, so grouping consecutive
    non-cut segments yields the maximal runs of audio to keep.
    """
    keep_ranges: list[tuple[float, float]] = []
    for seg in segments:
        if seg.kind == "cut":
            continue
        if keep_ranges and abs(keep_ranges[-1][1] - seg.fr_start) < 1e-6:
            keep_ranges[-1] = (keep_ranges[-1][0], seg.fr_end)
        else:
            keep_ranges.append((seg.fr_start, seg.fr_end))

    audio_ext = os.path.splitext(fr_info.path)[1] or ".mp3"
    part_paths = []
    for idx, (start, end) in enumerate(keep_ranges):
        part_path = os.path.join(work_dir, f"audio_{idx:04d}{audio_ext}")
        _extract_audio_range(tools, fr_path, fr_info, start, end, part_path)
        part_paths.append(part_path)

    concat_list_path = os.path.join(work_dir, "audio_segments.txt")
    with open(concat_list_path, "w", encoding="utf-8") as f:
        for p in part_paths:
            escaped = os.path.abspath(p).replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")

    concat_audio_path = os.path.join(work_dir, f"concat_audio{audio_ext}")
    _run([
        tools.ffmpeg, "-v", "error", "-y",
        "-f", "concat", "-safe", "0",
        "-i", concat_list_path,
        "-c", "copy",
        concat_audio_path,
    ])
    return concat_audio_path


def render(
    tools: FFmpegTools,
    segments: list[Segment],
    en_path: str,
    fr_path: str,
    en_info: VideoInfo,
    fr_info: VideoInfo,
    out_path: str,
    work_dir: str,
) -> None:
    os.makedirs(work_dir, exist_ok=True)

    has_cuts = any(seg.kind == "cut" for seg in segments)
    cut_duration = sum(seg.fr_duration for seg in segments if seg.kind == "cut")

    seg_paths = []
    for idx, seg in enumerate(segments):
        if seg.kind == "cut":
            continue
        seg_path = os.path.join(work_dir, f"seg_{idx:04d}.mp4")
        if seg.kind == "match":
            _encode_match_segment(tools, en_path, en_info, seg, seg_path)
        else:
            _encode_freeze_segment(tools, en_path, en_info, seg, seg_path, work_dir, idx)
        seg_paths.append(seg_path)

    concat_list_path = os.path.join(work_dir, "segments.txt")
    with open(concat_list_path, "w", encoding="utf-8") as f:
        for p in seg_paths:
            escaped = os.path.abspath(p).replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")

    concat_video_path = os.path.join(work_dir, "concat_video.mp4")
    _run([
        tools.ffmpeg, "-v", "error", "-y",
        "-f", "concat", "-safe", "0",
        "-i", concat_list_path,
        "-c", "copy",
        concat_video_path,
    ])

    if has_cuts:
        audio_path = _build_cut_audio(tools, segments, fr_path, fr_info, work_dir)
        audio_stream_spec = "1:0"
    else:
        audio_path = fr_path
        audio_stream_spec = f"1:{fr_info.audio_stream_index}"

    _run([
        tools.ffmpeg, "-v", "error", "-y",
        "-i", concat_video_path,
        "-i", audio_path,
        "-map", "0:v:0",
        "-map", audio_stream_spec,
        "-c:v", "copy",
        "-c:a", "copy",
        out_path,
    ])

    _verify_duration(tools, out_path, fr_info.duration - cut_duration)


def _verify_duration(tools: FFmpegTools, out_path: str, expected_duration: float, tolerance: float = 0.5) -> None:
    info = probe(tools, out_path)
    diff = info.duration - expected_duration
    if abs(diff) > tolerance:
        raise RuntimeError(
            f"Durée finale ({info.duration:.3f}s) trop éloignée de la durée audio FR attendue "
            f"({expected_duration:.3f}s), écart={diff:.3f}s. L'EDL ou le rendu a probablement un bug."
        )


def cleanup_work_dir(work_dir: str) -> None:
    shutil.rmtree(work_dir, ignore_errors=True)
