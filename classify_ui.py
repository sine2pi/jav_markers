#!/usr/bin/env python3
"""Tkinter front end for classify_video.py."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Mapping

SCRIPT_DIR = Path(__file__).resolve().parent
CLASSIFIER_PATH = SCRIPT_DIR / "classify_video.py"
APPDATA_DIR = os.environ.get("APPDATA")
DEFAULT_OUTPUT = (
    Path(APPDATA_DIR)
    / "Godot"
    / "app_userdata"
    / "SimpleVRPlayer"
    / "vr_player_videos.json"
    if APPDATA_DIR
    else SCRIPT_DIR / "acts.json"
)
VIDEO_TYPES = (
    ("Video files", "*.mp4 *.mkv *.mov *.avi *.webm *.m4v"),
    ("All files", "*.*"),
)


def discover_checkpoints(directory: Path) -> list[Path]:
    checkpoints = [
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".pt", ".pth"}
    ]
    return sorted(
        checkpoints,
        key=lambda path: (
            path.name != "frame_act_head.pt",
            path.name.lower(),
        ),
    )


def parse_float(value: str, label: str, minimum: float = 0.0) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{label} must be a valid number.") from exc
    if parsed < minimum:
        raise ValueError(f"{label} must be at least {minimum}.")
    return parsed


def parse_int(value: str, label: str, minimum: int = 1) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{label} must be a whole number.") from exc
    if parsed < minimum:
        raise ValueError(f"{label} must be at least {minimum}.")
    return parsed


def build_classifier_command(
    video_paths: list[Path],
    model_path: Path,
    settings: Mapping[str, str | bool],
) -> list[str]:
    if not video_paths:
        raise ValueError("Select at least one video.")
    missing_videos = [path for path in video_paths if not path.is_file()]
    if missing_videos:
        raise ValueError(f"Video not found: {missing_videos[0]}")
    if not model_path.is_file():
        raise ValueError(f"Classifier checkpoint not found: {model_path}")

    output_value = str(settings["output"]).strip()
    if not output_value:
        raise ValueError("Select an output JSON library.")
    output_path = Path(output_value)
    sample_interval = parse_float(str(settings["sample_interval"]), "Sample interval", 0.1)
    smooth_window = parse_float(str(settings["smooth_window"]), "Smooth window", 0.0)
    min_on = parse_float(str(settings["min_on"]), "Minimum on", 0.0)
    min_off = parse_float(str(settings["min_off"]), "Minimum off", 0.0)
    min_segment = parse_float(str(settings["min_segment"]), "Minimum segment", 0.0)
    entry_threshold = parse_float(str(settings["entry_threshold"]), "Entry threshold", 0.0)
    exit_threshold = parse_float(str(settings["exit_threshold"]), "Exit threshold", 0.0)
    score_margin = parse_float(str(settings["score_margin"]), "Score margin", 0.0)
    batch_size = parse_int(str(settings["batch_size"]), "Batch size", 1)
    if entry_threshold > 1.0 or exit_threshold > 1.0:
        raise ValueError("Entry and exit thresholds cannot exceed 1.")
    if exit_threshold > entry_threshold:
        raise ValueError("Exit threshold cannot exceed entry threshold.")

    command = [
        sys.executable,
        str(CLASSIFIER_PATH),
        *(str(path) for path in video_paths),
        "--checkpoint",
        str(model_path),
        "--output",
        str(output_path),
        "--sample-interval",
        str(sample_interval),
        "--smooth-window",
        str(smooth_window),
        "--min-on",
        str(min_on),
        "--min-off",
        str(min_off),
        "--min-segment",
        str(min_segment),
        "--entry-threshold",
        str(entry_threshold),
        "--exit-threshold",
        str(exit_threshold),
        "--score-margin",
        str(score_margin),
        "--batch-size",
        str(batch_size),
        "--stereo-sbs",
        str(settings["stereo_sbs"]),
        "--event-mode",
        str(settings["event_mode"]),
        "--device",
        str(settings["device"]),
    ]
    if settings["refine_boundaries"]:
        command.extend(
            [
                "--refine-boundaries",
                "--refine-interval",
                str(parse_float(str(settings["refine_interval"]), "Refine interval", 0.1)),
                "--refine-window",
                str(parse_float(str(settings["refine_window"]), "Refine window", 0.0)),
            ]
        )
    score_output = str(settings.get("score_output", "")).strip()
    if score_output:
        command.extend(["--score-output", score_output])
    return command


class ClassifierApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("JAV Act Classifier")
        self.root.geometry("850x740")
        self.root.minsize(720, 620)
        self.process: subprocess.Popen[str] | None = None
        self.log_queue: queue.Queue[str | tuple[str, int]] = queue.Queue()

        self.video_paths: list[Path] = []
        self.model_var = tk.StringVar()
        self.output_var = tk.StringVar(value=str(DEFAULT_OUTPUT))
        self.score_output_var = tk.StringVar()
        self.stereo_var = tk.StringVar(value="left")
        self.sample_interval_var = tk.StringVar(value="5")
        self.smooth_window_var = tk.StringVar(value="10")
        self.min_on_var = tk.StringVar(value="4")
        self.min_off_var = tk.StringVar(value="4")
        self.min_segment_var = tk.StringVar(value="25")
        self.entry_threshold_var = tk.StringVar(value="0.6")
        self.exit_threshold_var = tk.StringVar(value="0.4")
        self.score_margin_var = tk.StringVar(value="0.05")
        self.batch_size_var = tk.StringVar(value="2")
        self.device_var = tk.StringVar(value="auto")
        self.event_mode_var = tk.StringVar(value="primary")
        self.refine_var = tk.BooleanVar(value=False)
        self.refine_interval_var = tk.StringVar(value="0.5")
        self.refine_window_var = tk.StringVar(value="8")
        self.command_var = tk.StringVar()

        outer = ttk.Frame(root, padding=10)
        outer.pack(fill="both", expand=True)
        ttk.Label(
            outer,
            text="Video Act Classifier",
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")
        ttk.Label(
            outer,
            text="Runs the provided classifier and merges cuepoints into one player library.",
        ).pack(anchor="w", pady=(0, 8))

        self._build_paths(outer)
        self._build_settings(outer)
        self._build_command_and_controls(outer)
        self._build_log(outer)

        self.refresh_models()
        for variable in self._tracked_variables():
            variable.trace_add("write", lambda *_: self.root.after_idle(self.update_command))
        self.update_command()
        self.root.after(100, self.drain_log)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_paths(self, parent: ttk.Frame) -> None:
        group = ttk.LabelFrame(parent, text="Inputs and output", padding=8)
        group.pack(fill="x", pady=4)

        video_frame = ttk.Frame(group)
        video_frame.pack(fill="x")
        ttk.Label(video_frame, text="Videos", width=14, anchor="w").pack(side="left")
        list_frame = ttk.Frame(video_frame)
        list_frame.pack(side="left", fill="x", expand=True)
        self.video_list = tk.Listbox(list_frame, height=4, selectmode="extended")
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.video_list.yview)
        self.video_list.configure(yscrollcommand=scrollbar.set)
        self.video_list.pack(side="left", fill="x", expand=True)
        scrollbar.pack(side="right", fill="y")
        video_buttons = ttk.Frame(video_frame)
        video_buttons.pack(side="left", padx=(6, 0))
        ttk.Button(video_buttons, text="Add...", command=self.add_videos, width=9).pack()
        ttk.Button(
            video_buttons,
            text="Remove",
            command=self.remove_selected_videos,
            width=9,
        ).pack(pady=3)
        ttk.Button(
            video_buttons,
            text="Clear",
            command=self.clear_videos,
            width=9,
        ).pack()

        self._path_row(
            group,
            "Model",
            self.model_var,
            self.browse_model,
            combo=True,
        )
        model_note = ttk.Frame(group)
        model_note.pack(fill="x", pady=(0, 4))
        ttk.Label(
            model_note,
            text="All .pt/.pth files in this folder are listed for experimentation.",
        ).pack(side="left", padx=(118, 0))
        ttk.Button(model_note, text="Refresh models", command=self.refresh_models).pack(
            side="right"
        )

        self._path_row(group, "JSON library", self.output_var, self.browse_output)
        self._path_row(
            group,
            "Score debug JSON",
            self.score_output_var,
            self.browse_score_output,
        )

    def _build_settings(self, parent: ttk.Frame) -> None:
        group = ttk.LabelFrame(parent, text="Classifier settings", padding=8)
        group.pack(fill="x", pady=4)
        rows = [
            (
                "Sample seconds",
                self.sample_interval_var,
                "Smooth window",
                self.smooth_window_var,
                "Min segment",
                self.min_segment_var,
            ),
            (
                "Min on",
                self.min_on_var,
                "Min off",
                self.min_off_var,
                "Batch size",
                self.batch_size_var,
            ),
            (
                "Entry threshold",
                self.entry_threshold_var,
                "Exit threshold",
                self.exit_threshold_var,
                "Score margin",
                self.score_margin_var,
            ),
        ]
        for label1, var1, label2, var2, label3, var3 in rows:
            row = ttk.Frame(group)
            row.pack(fill="x", pady=2)
            self._entry(row, label1, var1)
            self._entry(row, label2, var2)
            self._entry(row, label3, var3)

        option_row = ttk.Frame(group)
        option_row.pack(fill="x", pady=(5, 2))
        ttk.Label(option_row, text="Stereo SBS eye").pack(side="left")
        ttk.Combobox(
            option_row,
            textvariable=self.stereo_var,
            values=("none", "left", "right"),
            state="readonly",
            width=8,
        ).pack(side="left", padx=(6, 18))
        ttk.Label(option_row, text="Event mode").pack(side="left")
        ttk.Combobox(
            option_row,
            textvariable=self.event_mode_var,
            values=("primary", "multi"),
            state="readonly",
            width=10,
        ).pack(side="left", padx=(6, 18))
        ttk.Label(option_row, text="Device").pack(side="left")
        ttk.Combobox(
            option_row,
            textvariable=self.device_var,
            values=("auto", "cuda", "cpu"),
            state="readonly",
            width=8,
        ).pack(side="left", padx=(6, 0))

        refine_row = ttk.Frame(group)
        refine_row.pack(fill="x", pady=(4, 0))
        ttk.Checkbutton(
            refine_row,
            text="Refine boundaries (adds extra seeks)",
            variable=self.refine_var,
            command=self.update_command,
        ).pack(side="left")
        self._entry(refine_row, "Refine interval", self.refine_interval_var)
        self._entry(refine_row, "Refine window", self.refine_window_var)

    def _build_command_and_controls(self, parent: ttk.Frame) -> None:
        group = ttk.LabelFrame(parent, text="Command", padding=5)
        group.pack(fill="x", pady=5)
        ttk.Entry(group, textvariable=self.command_var, state="readonly").pack(
            side="left", fill="x", expand=True
        )
        ttk.Button(group, text="Copy", command=self.copy_command, width=8).pack(
            side="left", padx=(5, 0)
        )

        controls = ttk.Frame(parent)
        controls.pack(fill="x")
        self.start_button = ttk.Button(
            controls,
            text="Classify",
            command=self.start,
        )
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(
            controls,
            text="Stop",
            command=self.stop,
            state="disabled",
        )
        self.stop_button.pack(side="left", padx=5)
        ttk.Button(
            controls,
            text="Open JSON",
            command=self.open_output,
        ).pack(side="right")

    def _build_log(self, parent: ttk.Frame) -> None:
        group = ttk.LabelFrame(parent, text="Log and timing", padding=5)
        group.pack(fill="both", expand=True, pady=(6, 0))
        self.log_text = tk.Text(group, height=12, state="disabled", wrap="word")
        scrollbar = ttk.Scrollbar(group, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    @staticmethod
    def _entry(parent: ttk.Frame, label: str, variable: tk.StringVar) -> None:
        ttk.Label(parent, text=label).pack(side="left", padx=(0, 4))
        ttk.Entry(parent, textvariable=variable, width=9).pack(side="left", padx=(0, 16))

    def _path_row(
        self,
        parent: ttk.Frame,
        label: str,
        variable: tk.StringVar,
        browse_command,
        combo: bool = False,
    ) -> None:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label, width=14, anchor="w").pack(side="left")
        if combo:
            self.model_combo = ttk.Combobox(
                row,
                textvariable=variable,
                state="readonly",
            )
            self.model_combo.pack(side="left", fill="x", expand=True, padx=4)
        else:
            ttk.Entry(row, textvariable=variable).pack(
                side="left", fill="x", expand=True, padx=4
            )
        ttk.Button(row, text="Browse...", command=browse_command).pack(side="left")

    def _tracked_variables(self) -> tuple[tk.Variable, ...]:
        return (
            self.model_var,
            self.output_var,
            self.score_output_var,
            self.stereo_var,
            self.sample_interval_var,
            self.smooth_window_var,
            self.min_on_var,
            self.min_off_var,
            self.min_segment_var,
            self.entry_threshold_var,
            self.exit_threshold_var,
            self.score_margin_var,
            self.batch_size_var,
            self.device_var,
            self.event_mode_var,
            self.refine_var,
            self.refine_interval_var,
            self.refine_window_var,
        )

    def refresh_models(self) -> None:
        models = discover_checkpoints(SCRIPT_DIR)
        self.model_combo.configure(values=[path.name for path in models])
        if models:
            current = self.model_var.get()
            names = [path.name for path in models]
            selected = current if current in names else names[0]
            self.model_var.set(selected)
            self.update_command()
        else:
            self.model_var.set("")
            self.log("No .pt or .pth checkpoints found in the application folder.")

    def add_videos(self) -> None:
        paths = filedialog.askopenfilenames(filetypes=VIDEO_TYPES)
        for raw_path in paths:
            path = Path(raw_path)
            if path not in self.video_paths:
                self.video_paths.append(path)
                self.video_list.insert("end", str(path))
        self.update_command()

    def remove_selected_videos(self) -> None:
        selected = set(self.video_list.curselection())
        self.video_paths = [
            path for index, path in enumerate(self.video_paths) if index not in selected
        ]
        self._reload_video_list()
        self.update_command()

    def clear_videos(self) -> None:
        self.video_paths.clear()
        self.video_list.delete(0, "end")
        self.update_command()

    def _reload_video_list(self) -> None:
        self.video_list.delete(0, "end")
        for path in self.video_paths:
            self.video_list.insert("end", str(path))

    def browse_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Select classifier checkpoint",
            initialdir=SCRIPT_DIR,
            filetypes=(("PyTorch checkpoints", "*.pt *.pth"), ("All files", "*.*")),
        )
        if path:
            selected = Path(path)
            values = list(self.model_combo.cget("values"))
            if selected.parent == SCRIPT_DIR and selected.name not in values:
                values.append(selected.name)
                self.model_combo.configure(values=values)
                self.model_var.set(selected.name)
            else:
                self.model_var.set(str(selected))
            self.update_command()

    def browse_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Select video library JSON",
            initialfile=Path(self.output_var.get()).name,
            initialdir=str(Path(self.output_var.get()).parent),
            defaultextension=".json",
            filetypes=(("JSON files", "*.json"), ("All files", "*.*")),
        )
        if path:
            self.output_var.set(path)

    def browse_score_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Optional score diagnostic JSON",
            defaultextension=".json",
            filetypes=(("JSON files", "*.json"), ("All files", "*.*")),
        )
        if path:
            self.score_output_var.set(path)

    def settings(self) -> dict[str, str | bool]:
        return {
            "output": self.output_var.get().strip(),
            "score_output": self.score_output_var.get().strip(),
            "sample_interval": self.sample_interval_var.get().strip(),
            "smooth_window": self.smooth_window_var.get().strip(),
            "min_on": self.min_on_var.get().strip(),
            "min_off": self.min_off_var.get().strip(),
            "min_segment": self.min_segment_var.get().strip(),
            "entry_threshold": self.entry_threshold_var.get().strip(),
            "exit_threshold": self.exit_threshold_var.get().strip(),
            "score_margin": self.score_margin_var.get().strip(),
            "batch_size": self.batch_size_var.get().strip(),
            "stereo_sbs": self.stereo_var.get(),
            "event_mode": self.event_mode_var.get(),
            "device": self.device_var.get(),
            "refine_boundaries": self.refine_var.get(),
            "refine_interval": self.refine_interval_var.get().strip(),
            "refine_window": self.refine_window_var.get().strip(),
        }

    def selected_model_path(self) -> Path:
        raw_path = Path(self.model_var.get())
        if not raw_path.is_absolute() and raw_path.parent == Path("."):
            return SCRIPT_DIR / raw_path
        return raw_path

    def build_command(self) -> list[str]:
        return build_classifier_command(
            self.video_paths,
            self.selected_model_path(),
            self.settings(),
        )

    def update_command(self) -> None:
        try:
            command = self.build_command()
        except ValueError:
            command = [
                sys.executable,
                str(CLASSIFIER_PATH),
                "[select video]",
                "--checkpoint",
                self.model_var.get() or "[select model]",
                "--output",
                self.output_var.get(),
            ]
        self.command_var.set(subprocess.list2cmdline(command))

    def copy_command(self) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(self.command_var.get())
        self.log("Command copied to clipboard.")

    def start(self) -> None:
        if self.process and self.process.poll() is None:
            return
        try:
            command = self.build_command()
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return

        self.command_var.set(subprocess.list2cmdline(command))
        self.log(f"$ {self.command_var.get()}")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        environment = os.environ.copy()
        environment["PYTHONUNBUFFERED"] = "1"
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        try:
            self.process = subprocess.Popen(
                command,
                cwd=SCRIPT_DIR,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                bufsize=1,
                creationflags=flags,
                env=environment,
            )
        except OSError as exc:
            self.log(f"Could not start classifier: {exc}")
            self._set_finished()
            messagebox.showerror("Start failed", str(exc))
            return
        threading.Thread(target=self.read_process_output, daemon=True).start()

    def read_process_output(self) -> None:
        if self.process is None:
            return
        process = self.process
        if process.stdout:
            for line in process.stdout:
                self.log_queue.put(line.rstrip("\n"))
        self.log_queue.put(("done", process.wait()))

    def drain_log(self) -> None:
        try:
            while True:
                item = self.log_queue.get_nowait()
                if isinstance(item, tuple) and item[0] == "done":
                    return_code = item[1]
                    if return_code == 0:
                        self.log("Classification completed successfully.")
                        messagebox.showinfo("Complete", "Classification completed successfully.")
                    else:
                        self.log(f"Classifier stopped with exit code {return_code}.")
                    self._set_finished()
                else:
                    self.log(str(item))
        except queue.Empty:
            pass
        self.root.after(100, self.drain_log)

    def log(self, message: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def stop(self) -> None:
        if not self.process or self.process.poll() is not None:
            return
        self.log("Stopping classifier...")
        try:
            if os.name == "nt":
                self.process.send_signal(subprocess.CTRL_BREAK_EVENT)
            else:
                self.process.terminate()
        except (OSError, ValueError):
            self.process.terminate()

    def open_output(self) -> None:
        output = Path(self.output_var.get())
        if not output.is_file():
            messagebox.showwarning("JSON not found", f"Output does not exist yet:\n{output}")
            return
        if os.name == "nt":
            os.startfile(output)
        else:
            subprocess.Popen(["xdg-open", str(output)])

    def _set_finished(self) -> None:
        self.process = None
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")

    def close(self) -> None:
        if self.process and self.process.poll() is None:
            if not messagebox.askyesno(
                "Classifier running",
                "A classification is still running. Stop it and close?",
            ):
                return
            self.stop()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    ClassifierApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
