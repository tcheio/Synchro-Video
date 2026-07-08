"""Generate a lightweight QC report: paired FR/EN thumbnails at each segment."""
from __future__ import annotations

import os
import subprocess

from .edl import Segment, summarize
from .ffmpeg_utils import FFmpegTools


def _extract_frame(tools: FFmpegTools, video_path: str, timestamp: float, out_path: str) -> None:
    cmd = [
        tools.ffmpeg, "-v", "error", "-y",
        "-ss", f"{max(0.0, timestamp):.3f}",
        "-i", video_path,
        "-frames:v", "1",
        "-q:v", "3",
        out_path,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"Échec extraction frame QC à t={timestamp}: {proc.stderr.decode(errors='replace')}")


def generate(tools: FFmpegTools, segments: list[Segment], fr_path: str, en_path: str, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    thumbs_dir = os.path.join(out_dir, "thumbs")
    os.makedirs(thumbs_dir, exist_ok=True)

    rows = []
    for idx, seg in enumerate(segments):
        fr_thumb = os.path.join(thumbs_dir, f"seg{idx:03d}_fr.jpg")
        _extract_frame(tools, fr_path, seg.fr_start, fr_thumb)

        en_time = seg.en_start if seg.kind == "match" else seg.freeze_source_time
        en_thumb = None
        if en_time is not None:
            en_thumb = os.path.join(thumbs_dir, f"seg{idx:03d}_en.jpg")
            _extract_frame(tools, en_path, en_time, en_thumb)

        rows.append((idx, seg, fr_thumb, en_thumb))

    summary = summarize(segments)
    report_path = os.path.join(out_dir, "report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Rapport QC — alignement FR/EN\n\n")
        f.write(f"- Segments : {summary['segment_count']}\n")
        f.write(f"- Durée totale (match) : {summary['match_duration']:.1f}s\n")
        f.write(f"- Durée totale (freeze) : {summary['freeze_duration']:.1f}s\n")
        f.write(f"- Durée totale : {summary['total_duration']:.1f}s\n")
        f.write(f"- Segments signalés (ralenti agressif) : {summary['flagged_count']}\n\n")
        f.write("| # | type | FR début | FR fin | durée | facteur | vignette FR | vignette EN |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for idx, seg, fr_thumb, en_thumb in rows:
            fr_rel = os.path.relpath(fr_thumb, out_dir).replace("\\", "/")
            en_rel = os.path.relpath(en_thumb, out_dir).replace("\\", "/") if en_thumb else None
            factor_str = f"{seg.factor:.3f}" if seg.factor is not None else "-"
            flag = " ⚠" if seg.flagged else ""
            en_cell = f"![en]({en_rel})" if en_rel else "-"
            f.write(
                f"| {idx} | {seg.kind}{flag} | {seg.fr_start:.1f}s | {seg.fr_end:.1f}s | "
                f"{seg.fr_duration:.1f}s | {factor_str} | ![fr]({fr_rel}) | {en_cell} |\n"
            )
    return report_path
