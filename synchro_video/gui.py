"""Minimal Tkinter GUI wrapping the "tout-en-un" (align + qc + render) pipeline.

Runs the pipeline on a background thread and streams the same progress
messages the CLI prints to stdout into a log box, so behavior stays identical
to `python -m synchro_video run` — this is a thin front-end, not a second
implementation of the pipeline.
"""
from __future__ import annotations

import contextlib
import io
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import cli as cli_mod
from . import config
from . import edl as edl_mod
from . import qc as qc_mod
from . import render as render_mod
from . import upscale as upscale_mod
from .ffmpeg_utils import resolve_ffmpeg
from .probe import probe as probe_video


class _QueueWriter(io.TextIOBase):
    """File-like object that pushes each write onto a queue for the UI thread to drain."""

    def __init__(self, q: "queue.Queue[str]"):
        self._q = q

    def write(self, s: str) -> int:
        if s:
            self._q.put(s)
        return len(s)

    def flush(self) -> None:
        pass  # nothing buffered: write() already pushes straight onto the queue


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("SynchroVideo")
        root.geometry("720x520")

        self.en_path = tk.StringVar()
        self.fr_path = tk.StringVar()
        self.out_path = tk.StringVar()
        self.cut_gaps = tk.BooleanVar(value=False)
        self.upscale_en = tk.BooleanVar(value=False)

        self._log_queue: "queue.Queue[str]" = queue.Queue()
        self._running = False

        self._build_widgets()
        self.root.after(100, self._drain_log_queue)

    def _build_widgets(self) -> None:
        pad = {"padx": 8, "pady": 6}

        form = ttk.Frame(self.root)
        form.pack(fill="x", **pad)
        form.columnconfigure(1, weight=1)

        ttk.Label(form, text="Vidéo EN (bonne vidéo)").grid(row=0, column=0, sticky="w")
        ttk.Entry(form, textvariable=self.en_path).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(form, text="Parcourir…", command=self._pick_en).grid(row=0, column=2)

        ttk.Label(form, text="Audio/vidéo FR (bon audio)").grid(row=1, column=0, sticky="w")
        ttk.Entry(form, textvariable=self.fr_path).grid(row=1, column=1, sticky="ew", padx=6)
        ttk.Button(form, text="Parcourir…", command=self._pick_fr).grid(row=1, column=2)

        ttk.Label(form, text="Fichier de sortie").grid(row=2, column=0, sticky="w")
        ttk.Entry(form, textvariable=self.out_path).grid(row=2, column=1, sticky="ew", padx=6)
        ttk.Button(form, text="Enregistrer sous…", command=self._pick_out).grid(row=2, column=2)

        options = ttk.Frame(self.root)
        options.pack(fill="x", **pad)
        ttk.Checkbutton(
            options,
            text="Couper les segments sans correspondance EN (outro/interludes) au lieu de figer une image",
            variable=self.cut_gaps,
        ).pack(anchor="w")
        ttk.Checkbutton(
            options,
            text="Upscale IA du fichier EN vers 1080p avant le rendu (Real-ESRGAN — ajoute ~1h/épisode, nécessite un GPU compatible Vulkan)",
            variable=self.upscale_en,
        ).pack(anchor="w")

        actions = ttk.Frame(self.root)
        actions.pack(fill="x", **pad)
        self.run_button = ttk.Button(actions, text="Lancer l'export", command=self._on_run)
        self.run_button.pack(side="left")
        self.status_label = ttk.Label(actions, text="")
        self.status_label.pack(side="left", padx=12)

        log_frame = ttk.Frame(self.root)
        log_frame.pack(fill="both", expand=True, **pad)
        self.log_text = tk.Text(log_frame, state="disabled", wrap="word")
        scrollbar = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def _pick_en(self) -> None:
        path = filedialog.askopenfilename(title="Choisir la vidéo EN")
        if path:
            self.en_path.set(path)

    def _pick_fr(self) -> None:
        path = filedialog.askopenfilename(title="Choisir le fichier FR")
        if path:
            self.fr_path.set(path)

    def _pick_out(self) -> None:
        path = filedialog.asksaveasfilename(title="Fichier de sortie", defaultextension=".mp4",
                                             filetypes=[("MP4", "*.mp4")])
        if path:
            self.out_path.set(path)

    def _on_run(self) -> None:
        if self._running:
            return
        en, fr, out = self.en_path.get().strip(), self.fr_path.get().strip(), self.out_path.get().strip()
        if not en or not fr or not out:
            messagebox.showerror("SynchroVideo", "Renseignez les deux fichiers d'entrée et le fichier de sortie.")
            return
        if not os.path.isfile(en):
            messagebox.showerror("SynchroVideo", f"Fichier EN introuvable :\n{en}")
            return
        if not os.path.isfile(fr):
            messagebox.showerror("SynchroVideo", f"Fichier FR introuvable :\n{fr}")
            return

        self._running = True
        self.run_button.configure(state="disabled")
        self.status_label.configure(text="Export en cours…")
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

        thread = threading.Thread(
            target=self._run_pipeline,
            args=(en, fr, out, self.cut_gaps.get(), self.upscale_en.get()),
            daemon=True,
        )
        thread.start()

    def _run_pipeline(self, en: str, fr: str, out: str, cut_gaps: bool, upscale_en: bool) -> None:
        writer = _QueueWriter(self._log_queue)
        try:
            with contextlib.redirect_stdout(writer):
                tools = resolve_ffmpeg(None)
                base = os.path.splitext(out)[0]

                # Alignment always runs against the original EN file (fast, and
                # frame timestamps are unaffected by upscaling) — only the render
                # step needs the higher-resolution master.
                segments, en_info, fr_info = cli_mod._compute_edl(
                    tools, en, fr, config.GAP_OPEN, config.GAP_EXTEND, config.SAMPLE_FPS,
                )
                if cut_gaps:
                    segments = edl_mod.convert_gaps_to_cuts(segments)

                edl_path = base + ".edl.json"
                edl_mod.save_json(segments, edl_path)
                edl_mod.save_csv(segments, base + ".edl.csv")

                qc_dir = base + ".qc"
                report_path = qc_mod.generate(tools, segments, fr, en, qc_dir)
                print(f"EDL: {edl_path}\nRapport QC: {report_path}")

                render_en_path, render_en_info = en, en_info
                if upscale_en:
                    realesrgan_tools = upscale_mod.resolve_realesrgan(None)
                    upscaled_en_path = base + ".en_upscaled.mp4"
                    upscale_work_dir = base + ".upscale_work"
                    print("Upscale IA du fichier EN vers 1080p (peut prendre ~1h)…")

                    def _upscale_progress(done: int, total: int) -> None:
                        print(f"  upscale: {done}/{total} frames ({done / total * 100:.1f}%)")

                    upscale_mod.upscale_video(
                        realesrgan_tools, tools, en, upscaled_en_path, upscale_work_dir,
                        progress_cb=_upscale_progress,
                    )
                    upscale_mod.cleanup_work_dir(upscale_work_dir)
                    print(f"Upscale terminé -> {upscaled_en_path}")
                    render_en_path = upscaled_en_path
                    render_en_info = probe_video(tools, upscaled_en_path)

                work_dir = base + ".work"
                render_mod.render(tools, segments, render_en_path, fr, render_en_info, fr_info, out, work_dir)
                render_mod.cleanup_work_dir(work_dir)
                print(f"Rendu terminé -> {out}")
            self._log_queue.put("__DONE__")
        except Exception as exc:  # noqa: BLE001 - surface any failure to the GUI log/dialog
            self._log_queue.put(f"\nERREUR: {exc}\n")
            self._log_queue.put("__FAILED__")

    def _drain_log_queue(self) -> None:
        try:
            while True:
                item = self._log_queue.get_nowait()
                if item == "__DONE__":
                    self._on_finished(success=True)
                elif item == "__FAILED__":
                    self._on_finished(success=False)
                else:
                    self.log_text.configure(state="normal")
                    self.log_text.insert("end", item)
                    self.log_text.see("end")
                    self.log_text.configure(state="disabled")
        except queue.Empty:
            pass
        self.root.after(100, self._drain_log_queue)

    def _on_finished(self, success: bool) -> None:
        self._running = False
        self.run_button.configure(state="normal")
        if success:
            self.status_label.configure(text="Terminé.")
            messagebox.showinfo("SynchroVideo", f"Export terminé :\n{self.out_path.get()}")
        else:
            self.status_label.configure(text="Échec.")
            messagebox.showerror("SynchroVideo", "L'export a échoué, voir le journal pour le détail.")


def launch() -> None:
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    launch()
