"""SynchroVideo CLI: align a French audio dub onto a better-quality but
differently-edited English video track, without ever cutting the French audio."""
from __future__ import annotations

import argparse
import os
import sys
import time

from . import align, config, edl as edl_mod, fingerprint, qc as qc_mod, render as render_mod, upscale as upscale_mod
from .extract_frames import extract_hash_frames
from .ffmpeg_utils import resolve_ffmpeg
from .probe import probe as probe_video


def _add_common_ffmpeg_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ffmpeg-dir", default=None, help="Dossier contenant ffmpeg.exe/ffprobe.exe")


def cmd_probe(args: argparse.Namespace) -> None:
    tools = resolve_ffmpeg(args.ffmpeg_dir)
    en_info = probe_video(tools, args.en)
    fr_info = probe_video(tools, args.fr)
    print("EN:", en_info)
    print("FR:", fr_info)


def _compute_edl(tools, en_path, fr_path, gap_open, gap_extend, sample_fps):
    en_info = probe_video(tools, en_path)
    fr_info = probe_video(tools, fr_path)

    print(f"Extraction des frames EN ({en_path})...")
    t0 = time.time()
    en_frames = extract_hash_frames(tools, en_path, en_info.video_stream_index, sample_fps)
    print(f"  {en_frames.frames.shape[0]} frames en {time.time() - t0:.1f}s")

    print(f"Extraction des frames FR ({fr_path})...")
    t0 = time.time()
    fr_frames = extract_hash_frames(tools, fr_path, fr_info.video_stream_index, sample_fps)
    print(f"  {fr_frames.frames.shape[0]} frames en {time.time() - t0:.1f}s")

    print("Calcul des empreintes perceptuelles (pHash)...")
    t0 = time.time()
    en_hashes = fingerprint.phash_sequence(en_frames.frames)
    fr_hashes = fingerprint.phash_sequence(fr_frames.frames)
    print(f"  fait en {time.time() - t0:.1f}s")

    print("Alignement (Needleman-Wunsch à gaps affines)...")
    t0 = time.time()
    path = align.compute_alignment(fr_hashes, en_hashes, gap_open=gap_open, gap_extend=gap_extend)
    print(f"  fait en {time.time() - t0:.1f}s, {len(path)} pas")

    segments = edl_mod.build_segments(path, fr_frames.timestamps, en_frames.timestamps, sample_fps)
    segments = edl_mod.snap_to_duration(segments, fr_info.duration)
    return segments, en_info, fr_info


def cmd_align(args: argparse.Namespace) -> None:
    tools = resolve_ffmpeg(args.ffmpeg_dir)
    segments, en_info, fr_info = _compute_edl(
        tools, args.en, args.fr, args.gap_open, args.gap_extend, args.sample_fps
    )

    edl_mod.save_json(segments, args.out)
    csv_path = os.path.splitext(args.out)[0] + ".csv"
    edl_mod.save_csv(segments, csv_path)

    summary = edl_mod.summarize(segments)
    print(f"\n{summary['segment_count']} segments -> {args.out} / {csv_path}")
    print(f"  match: {summary['match_duration']:.1f}s   freeze: {summary['freeze_duration']:.1f}s"
          f"   total: {summary['total_duration']:.1f}s (durée audio FR: {fr_info.duration:.1f}s)")
    if summary["flagged_count"]:
        print(f"  {summary['flagged_count']} segment(s) signalé(s) (ralenti agressif) -- à relire en QC:")
        for fr_start, fr_end, factor in summary["flagged_segments"]:
            print(f"    [{fr_start:.1f}s, {fr_end:.1f}s] facteur={factor:.2f}")


def cmd_qc(args: argparse.Namespace) -> None:
    tools = resolve_ffmpeg(args.ffmpeg_dir)
    segments = edl_mod.load_json(args.edl)
    report_path = qc_mod.generate(tools, segments, args.fr, args.en, args.out)
    print(f"Rapport QC: {report_path}")


def cmd_upscale(args: argparse.Namespace) -> None:
    tools = resolve_ffmpeg(args.ffmpeg_dir)
    realesrgan_tools = upscale_mod.resolve_realesrgan(args.realesrgan_dir)

    def _progress(done: int, total: int) -> None:
        print(f"  upscale: {done}/{total} frames ({done / total * 100:.1f}%)")

    work_dir = args.work_dir or (os.path.splitext(args.out)[0] + ".upscale_work")
    t0 = time.time()
    upscale_mod.upscale_video(
        realesrgan_tools, tools, args.in_path, args.out, work_dir,
        target_width=args.width, target_height=args.height, progress_cb=_progress,
    )
    print(f"Upscale terminé en {time.time() - t0:.1f}s -> {args.out}")
    if not args.keep_work_dir:
        upscale_mod.cleanup_work_dir(work_dir)


def cmd_render(args: argparse.Namespace) -> None:
    tools = resolve_ffmpeg(args.ffmpeg_dir)
    segments = edl_mod.load_json(args.edl)
    if args.cut_gaps:
        segments = edl_mod.convert_gaps_to_cuts(segments)
    en_info = probe_video(tools, args.en)
    fr_info = probe_video(tools, args.fr)

    work_dir = args.work_dir or (os.path.splitext(args.out)[0] + ".work")
    t0 = time.time()
    render_mod.render(tools, segments, args.en, args.fr, en_info, fr_info, args.out, work_dir)
    print(f"Rendu terminé en {time.time() - t0:.1f}s -> {args.out}")
    if not args.keep_work_dir:
        render_mod.cleanup_work_dir(work_dir)


def cmd_run(args: argparse.Namespace) -> None:
    tools = resolve_ffmpeg(args.ffmpeg_dir)
    segments, en_info, fr_info = _compute_edl(
        tools, args.en, args.fr, args.gap_open, args.gap_extend, args.sample_fps
    )
    if args.cut_gaps:
        segments = edl_mod.convert_gaps_to_cuts(segments)

    base = os.path.splitext(args.out)[0]
    edl_path = base + ".edl.json"
    edl_mod.save_json(segments, edl_path)
    edl_mod.save_csv(segments, base + ".edl.csv")

    qc_dir = base + ".qc"
    report_path = qc_mod.generate(tools, segments, args.fr, args.en, qc_dir)
    print(f"EDL: {edl_path}\nRapport QC: {report_path}")

    work_dir = args.work_dir or (base + ".work")
    t0 = time.time()
    render_mod.render(tools, segments, args.en, args.fr, en_info, fr_info, args.out, work_dir)
    print(f"Rendu terminé en {time.time() - t0:.1f}s -> {args.out}")
    if not args.keep_work_dir:
        render_mod.cleanup_work_dir(work_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="synchro_video")
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="Afficher les infos ffprobe des deux fichiers")
    p_probe.add_argument("--en", required=True)
    p_probe.add_argument("--fr", required=True)
    _add_common_ffmpeg_args(p_probe)
    p_probe.set_defaults(func=cmd_probe)

    p_align = sub.add_parser("align", help="Calculer l'alignement et produire l'EDL")
    p_align.add_argument("--en", required=True)
    p_align.add_argument("--fr", required=True)
    p_align.add_argument("--out", required=True, help="Chemin de sortie edl.json")
    p_align.add_argument("--sample-fps", type=float, default=config.SAMPLE_FPS)
    p_align.add_argument("--gap-open", type=float, default=config.GAP_OPEN)
    p_align.add_argument("--gap-extend", type=float, default=config.GAP_EXTEND)
    _add_common_ffmpeg_args(p_align)
    p_align.set_defaults(func=cmd_align)

    p_qc = sub.add_parser("qc", help="Générer les vignettes/rapport QC à partir d'un EDL")
    p_qc.add_argument("--edl", required=True)
    p_qc.add_argument("--en", required=True)
    p_qc.add_argument("--fr", required=True)
    p_qc.add_argument("--out", required=True, help="Dossier de sortie du rapport QC")
    _add_common_ffmpeg_args(p_qc)
    p_qc.set_defaults(func=cmd_qc)

    p_upscale = sub.add_parser(
        "upscale", help="Générer un master EN upscalé par IA (Real-ESRGAN), à utiliser ensuite comme --en"
    )
    p_upscale.add_argument("--in", dest="in_path", required=True, help="Fichier EN source (basse résolution)")
    p_upscale.add_argument("--out", required=True, help="Fichier EN upscalé produit")
    p_upscale.add_argument("--width", type=int, default=1920)
    p_upscale.add_argument("--height", type=int, default=1080)
    p_upscale.add_argument("--work-dir", default=None)
    p_upscale.add_argument("--keep-work-dir", action="store_true")
    p_upscale.add_argument("--realesrgan-dir", default=None, help="Dossier contenant realesrgan-ncnn-vulkan.exe + models/")
    _add_common_ffmpeg_args(p_upscale)
    p_upscale.set_defaults(func=cmd_upscale)

    p_render = sub.add_parser("render", help="Rendre la vidéo finale à partir d'un EDL")
    p_render.add_argument("--edl", required=True)
    p_render.add_argument("--en", required=True)
    p_render.add_argument("--fr", required=True)
    p_render.add_argument("--out", required=True)
    p_render.add_argument("--work-dir", default=None)
    p_render.add_argument("--keep-work-dir", action="store_true")
    p_render.add_argument(
        "--cut-gaps", action="store_true",
        help="Couper (vidéo + audio FR) les segments sans correspondance EN au lieu de figer une image",
    )
    _add_common_ffmpeg_args(p_render)
    p_render.set_defaults(func=cmd_render)

    p_run = sub.add_parser("run", help="Enchaîner align + qc + render")
    p_run.add_argument("--en", required=True)
    p_run.add_argument("--fr", required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--sample-fps", type=float, default=config.SAMPLE_FPS)
    p_run.add_argument("--gap-open", type=float, default=config.GAP_OPEN)
    p_run.add_argument("--gap-extend", type=float, default=config.GAP_EXTEND)
    p_run.add_argument("--work-dir", default=None)
    p_run.add_argument("--keep-work-dir", action="store_true")
    p_run.add_argument(
        "--cut-gaps", action="store_true",
        help="Couper (vidéo + audio FR) les segments sans correspondance EN au lieu de figer une image",
    )
    _add_common_ffmpeg_args(p_run)
    p_run.set_defaults(func=cmd_run)

    p_gui = sub.add_parser("gui", help="Lancer l'interface graphique")
    p_gui.set_defaults(func=cmd_gui)

    return parser


def cmd_gui(args: argparse.Namespace) -> None:
    from .gui import launch
    launch()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
