"""Build a renderable Edit Decision List (segment list) from a raw alignment path."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass

import numpy as np

from . import config


@dataclass
class Segment:
    kind: str  # "match" | "freeze" | "cut"
    fr_start: float
    fr_end: float
    en_start: float | None = None   # None for freeze/cut segments (no EN footage consumed)
    en_end: float | None = None
    factor: float | None = None     # only for match segments (setpts speed factor)
    freeze_source_time: float | None = None  # only for freeze segments (EN timestamp to hold)
    flagged: bool = False           # aggressive stretch (>SOFT_STRETCH_CAP) or hard-capped split
    # "cut" segments are never emitted by build_segments (auto behavior stays "freeze" for
    # gaps with no EN correspondence). They're a manual EDL edit: both the EN filler frame
    # and the FR audio for [fr_start, fr_end) are dropped entirely from the render.

    @property
    def fr_duration(self) -> float:
        return self.fr_end - self.fr_start


def _emit_match(fr_start_idx, fr_end_idx, en_start_idx, en_end_idx, fr_ts, en_ts, sample_dt, segments):
    """fr_end_idx / en_end_idx are the last included sample indices (inclusive)."""
    fr_start = float(fr_ts[fr_start_idx])
    fr_end = float(fr_ts[fr_end_idx]) + sample_dt
    en_start = float(en_ts[en_start_idx])
    en_end = float(en_ts[en_end_idx]) + sample_dt
    fr_dur = fr_end - fr_start
    en_dur = en_end - en_start
    if en_dur <= 0:
        return
    factor = fr_dur / en_dur

    if abs(factor - 1.0) <= config.SNAP_FACTOR_TOLERANCE:
        segments.append(Segment(
            kind="match", fr_start=fr_start, fr_end=fr_end,
            en_start=en_start, en_end=en_end, factor=1.0,
        ))
        return

    if factor > config.HARD_STRETCH_CAP:
        # Not enough EN footage exists to ever cover this FR audio span even at the
        # hard cap: stretch what's available by the hard cap, then freeze the last
        # frame for the remainder (unifies the "impossible stretch" and true-gap
        # fallback into a single rendering primitive).
        stretched_fr_dur = en_dur * config.HARD_STRETCH_CAP
        segments.append(Segment(
            kind="match", fr_start=fr_start, fr_end=fr_start + stretched_fr_dur,
            en_start=en_start, en_end=en_end, factor=config.HARD_STRETCH_CAP, flagged=True,
        ))
        segments.append(Segment(
            kind="freeze", fr_start=fr_start + stretched_fr_dur, fr_end=fr_end,
            freeze_source_time=en_end,
        ))
        return

    if factor < config.SPEEDUP_FLOOR:
        factor = config.SPEEDUP_FLOOR

    segments.append(Segment(
        kind="match", fr_start=fr_start, fr_end=fr_end,
        en_start=en_start, en_end=en_end, factor=factor,
        flagged=factor > config.SOFT_STRETCH_CAP,
    ))


def build_segments(
    path: list[tuple[int | None, int | None]],
    fr_timestamps,
    en_timestamps,
    sample_fps: float = config.SAMPLE_FPS,
) -> list[Segment]:
    sample_dt = 1.0 / sample_fps
    segments: list[Segment] = []

    run_kind = None  # "match" | "fr_gap" | "en_gap"
    run_fr_start = None
    run_en_start = None
    last_fr_idx = None
    last_en_idx = None
    last_known_en_idx = 0  # most recent EN sample seen so far, used to source freeze frames

    def flush():
        nonlocal run_kind
        if run_kind == "match":
            _emit_match(
                run_fr_start, last_fr_idx, run_en_start, last_en_idx,
                fr_timestamps, en_timestamps, sample_dt, segments,
            )
        elif run_kind == "fr_gap":
            fr_start = float(fr_timestamps[run_fr_start])
            fr_end = float(fr_timestamps[last_fr_idx]) + sample_dt
            source_time = float(en_timestamps[last_known_en_idx])
            segments.append(Segment(kind="freeze", fr_start=fr_start, fr_end=fr_end, freeze_source_time=source_time))
        # "en_gap" runs are intentionally dropped: they just advance the EN cursor
        # without producing any FR-timeline output.
        run_kind = None

    for fr_idx, en_idx in path:
        if fr_idx is not None and en_idx is not None:
            step_kind = "match"
        elif fr_idx is not None:
            step_kind = "fr_gap"
        else:
            step_kind = "en_gap"

        if step_kind != run_kind:
            flush()
            run_kind = step_kind
            run_fr_start = fr_idx
            run_en_start = en_idx

        if fr_idx is not None:
            last_fr_idx = fr_idx
        if en_idx is not None:
            last_en_idx = en_idx
            last_known_en_idx = en_idx

    flush()

    return _merge_short_segments(segments)


def _merge_short_segments(segments: list[Segment]) -> list[Segment]:
    if not segments:
        return segments
    merged: list[Segment] = [segments[0]]
    for seg in segments[1:]:
        if seg.fr_duration < config.MIN_SEGMENT_SEC:
            prev = merged[-1]
            prev.fr_end = seg.fr_end
            if prev.kind == "match" and prev.en_end is not None:
                en_dur = prev.en_end - prev.en_start
                if en_dur > 0:
                    prev.factor = max(
                        config.SPEEDUP_FLOOR, min(config.HARD_STRETCH_CAP, prev.fr_duration / en_dur)
                    )
                    prev.flagged = prev.factor > config.SOFT_STRETCH_CAP
        else:
            merged.append(seg)
    return merged


def _to_native(value):
    """Coerce numpy scalars (float64/bool_) picked up from array indexing to plain Python types."""
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def convert_gaps_to_cuts(segments: list[Segment]) -> list[Segment]:
    """Turn every "freeze" segment into a "cut": drop the frozen EN filler frame and
    the corresponding FR audio range entirely, instead of holding a still EN frame
    under the untouched FR audio. Opt-in (CLI `--cut-gaps` / GUI checkbox) — the
    default policy produced by build_segments stays "freeze"."""
    for seg in segments:
        if seg.kind == "freeze":
            seg.kind = "cut"
            seg.freeze_source_time = None
    return segments


def snap_to_duration(segments: list[Segment], total_duration: float) -> list[Segment]:
    """Adjust the last segment's end to exactly match the true (probed) FR audio
    duration, absorbing the small mismatch between the sample-count-derived
    duration and the container's declared duration (typically well under 1s)."""
    if not segments:
        return segments
    last = segments[-1]
    last.fr_end = total_duration
    if last.kind == "match" and last.en_end is not None:
        en_dur = last.en_end - last.en_start
        if en_dur > 0:
            last.factor = max(config.SPEEDUP_FLOOR, min(config.HARD_STRETCH_CAP, last.fr_duration / en_dur))
            last.flagged = last.factor > config.SOFT_STRETCH_CAP
    return segments


def save_json(segments: list[Segment], path: str) -> None:
    rows = [{k: _to_native(v) for k, v in asdict(s).items()} for s in segments]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)


def load_json(path: str) -> list[Segment]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [Segment(**d) for d in data]


def save_csv(segments: list[Segment], path: str) -> None:
    fields = ["kind", "fr_start", "fr_end", "fr_duration", "en_start", "en_end", "factor", "freeze_source_time", "flagged"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for s in segments:
            row = {k: _to_native(v) for k, v in asdict(s).items()}
            row["fr_duration"] = _to_native(s.fr_duration)
            writer.writerow(row)


def summarize(segments: list[Segment]) -> dict:
    match_dur = sum(s.fr_duration for s in segments if s.kind == "match")
    freeze_dur = sum(s.fr_duration for s in segments if s.kind == "freeze")
    flagged = [s for s in segments if s.flagged]
    return {
        "segment_count": len(segments),
        "match_duration": match_dur,
        "freeze_duration": freeze_dur,
        "total_duration": match_dur + freeze_dur,
        "flagged_count": len(flagged),
        "flagged_segments": [(s.fr_start, s.fr_end, s.factor) for s in flagged],
    }
