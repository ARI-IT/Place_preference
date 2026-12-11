"""Main window: one tab per step of the pipeline, a shared log and a status bar."""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .. import APP_NAME, __version__
from ..core.common import StopRequested
from .logview import LogView

SETTINGS_FILE = Path.home() / ".place_preference_gui.json"
WORK_DIR = Path.home() / "PlacePreference"
VIDEO_TYPES = [("Video files", "*.mp4 *.avi *.mov *.mkv *.m4v *.wmv"), ("All files", "*.*")]
MODEL_TYPES = [("YOLO model", "*.pt"), ("All files", "*.*")]
AUDIO_TYPES = [("Audio files", "*.wav *.ogg *.mp3 *.flac"), ("All files", "*.*")]
YAML_TYPES = [("YAML", "*.yaml *.yml"), ("All files", "*.*")]


class ScrollFrame(ttk.Frame):
    """Scrollable container; put widgets into ``self.inner``.

    The content is stretched to fill the visible area when that is larger than
    the content, and scrollbars allow reaching everything when it is smaller.
    ``horizontal=False``: content always as wide as the visible area (no
    horizontal scrolling). ``fill_height=False``: content keeps its natural height.
    Mouse-wheel scrolling is handled centrally by ``App._on_wheel``."""

    def __init__(self, master, horizontal=False, fill_height=False, fit_width=False, **kw):
        super().__init__(master, **kw)
        self.fit_width = fit_width  # make the visible area exactly as wide as the content
        self.horizontal = horizontal
        self.fill_height = fill_height
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0)
        self.inner = ttk.Frame(self.canvas)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vsb.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        if horizontal:
            hsb = ttk.Scrollbar(self, orient="horizontal", command=self.canvas.xview)
            self.canvas.configure(xscrollcommand=hsb.set)
            hsb.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.inner.bind("<Configure>", self._update)
        self.canvas.bind("<Configure>", self._update)

    def _update(self, _e=None):
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        rw, rh = self.inner.winfo_reqwidth(), self.inner.winfo_reqheight()
        if self.fit_width and int(self.canvas.cget("width")) != rw:
            self.canvas.configure(width=rw)
        w = max(cw, rw) if self.horizontal else cw
        h = max(ch, rh) if self.fill_height else rh
        self.canvas.itemconfigure(self._win, width=w, height=h)
        self.canvas.configure(scrollregion=(0, 0, w, h))

    def can_scroll(self, horizontal=False) -> bool:
        first, last = self.canvas.xview() if horizontal else self.canvas.yview()
        return first > 0.0 or last < 1.0

    def scroll(self, steps, horizontal=False):
        (self.canvas.xview_scroll if horizontal else self.canvas.yview_scroll)(steps, "units")


class VideoPanel(ttk.Frame):
    """Shows the most recent frame delivered by a worker thread."""

    def __init__(self, master, text="Video preview"):
        super().__init__(master)
        self.canvas = tk.Canvas(self, background="#202020", highlightthickness=0, width=480, height=320)
        self.canvas.pack(fill="both", expand=True)
        self._placeholder = text
        self._frame = None
        self._photo = None
        self.canvas.bind("<Configure>", lambda e: self._draw_placeholder())
        self._draw_placeholder()

    def _draw_placeholder(self):
        if self._photo is None:
            self.canvas.delete("all")
            self.canvas.create_text(self.canvas.winfo_width() // 2, self.canvas.winfo_height() // 2,
                                    text=self._placeholder, fill="#909090")

    def submit(self, frame_bgr):  # called from worker threads
        self._frame = frame_bgr

    def refresh(self):  # called from the Tk thread
        frame, self._frame = self._frame, None
        if frame is None:
            return
        from PIL import Image, ImageTk
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        h, w = frame.shape[:2]
        s = min(cw / w, ch / h)
        img = Image.fromarray(frame[:, :, ::-1]).resize((max(1, int(w * s)), max(1, int(h * s))))
        self._photo = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"{APP_NAME} {__version__}")
        # Fit the window to the screen (small laptop screens included).
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(1280, sw - 40)}x{min(900, sh - 100)}+10+10")
        self.minsize(500, 350)
        if sys.platform.startswith("linux"):  # Windows/macOS keep their native look
            try:
                ttk.Style(self).theme_use("clam")
            except tk.TclError:
                pass

        self._settings = self._load_settings()
        self.vars: dict[str, tk.Variable] = {}
        self.events: "queue.Queue[tuple]" = queue.Queue()
        self.busy = False
        self.stop_event = threading.Event()
        self.run_buttons: list[ttk.Button] = []
        self.rois: list[tuple] = [tuple(r) for r in self._settings.get("rois", [])]

        # Status bar with the Stop button: packed first at the bottom so it is
        # always visible; everything else scrolls (both directions) above it.
        bar = ttk.Frame(self)
        bar.pack(side="bottom", fill="x", padx=6, pady=(2, 6))
        self.status = ttk.Label(bar, text="Ready.")
        self.status.pack(side="left", fill="x", expand=True)
        self.progress = ttk.Progressbar(bar, length=200, mode="determinate")
        self.progress.pack(side="left", padx=6)
        self.stop_btn = ttk.Button(bar, text="Stop", command=self.request_stop, state="disabled")
        self.stop_btn.pack(side="left")
        ttk.Separator(self, orient="horizontal").pack(side="bottom", fill="x")

        self.main_scroll = ScrollFrame(self, horizontal=True, fill_height=True)
        self.main_scroll.pack(fill="both", expand=True)
        paned = ttk.PanedWindow(self.main_scroll.inner, orient="vertical")
        paned.pack(fill="both", expand=True, padx=6, pady=6)
        self.nb = ttk.Notebook(paned)
        paned.add(self.nb, weight=4)
        self.logview = LogView(paned)
        paned.add(self.logview, weight=1)

        self._build_organize_tab()
        self._build_finetune_tab()
        self._build_demo_tab()
        self._build_experiment_tab()

        for seq, horiz, steps in (("<Button-4>", False, -1), ("<Button-5>", False, 1),  # Linux
                                  ("<Shift-Button-4>", True, -1), ("<Shift-Button-5>", True, 1)):
            self.bind_all(seq, lambda e, h=horiz, n=steps: self._on_wheel(e, h, n))
        self.bind_all("<MouseWheel>", lambda e: self._on_wheel(e, False))
        self.bind_all("<Shift-MouseWheel>", lambda e: self._on_wheel(e, True))

        self.nb.select(self._settings.get("tab", 0))
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(50, self._poll_events)
        print(f"{APP_NAME} {__version__} - working folder for downloads: {os.getcwd()}")

    def _on_wheel(self, e, horizontal, steps=None):
        """Scroll the innermost scrollable area under the mouse that can still scroll."""
        if steps is None:
            if not e.delta:
                return
            if sys.platform == "darwin":  # macOS: small values per wheel event
                steps = -e.delta
            else:  # Windows: 120 per notch (touchpads send smaller values)
                steps = -int(e.delta / 120) or (-1 if e.delta > 0 else 1)
        try:
            w = self.winfo_containing(e.x_root, e.y_root)
        except (KeyError, tk.TclError):
            return
        while w is not None:
            if isinstance(w, (tk.Text, tk.Listbox)) or w.winfo_class() in ("TCombobox", "Treeview"):
                return  # these widgets scroll themselves
            if isinstance(w, ScrollFrame) and w.can_scroll(horizontal):
                w.scroll(steps, horizontal)
                return
            w = w.master

    # ------------------------------------------------------------------ settings / variables
    def _load_settings(self) -> dict:
        try:
            return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_settings(self):
        data = {"vars": {k: v.get() for k, v in self.vars.items()}, "rois": self.rois}
        try:
            data["tab"] = self.nb.index(self.nb.select())
            SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    def var(self, key, default, kind=tk.StringVar):
        saved = self._settings.get("vars", {}).get(key, default)
        try:
            v = kind(self, value=saved)
            v.get()
        except (tk.TclError, ValueError):
            v = kind(self, value=default)
        self.vars[key] = v
        return v

    # ------------------------------------------------------------------ widget helpers
    def _tab(self, title, description):
        outer = ttk.Frame(self.nb, padding=10)
        self.nb.add(outer, text=title)
        ttk.Label(outer, text=description, wraplength=1100, justify="left").pack(anchor="w", pady=(0, 8))
        return outer

    def path_row(self, parent, row, label, key, mode="dir", filetypes=None, default="", width=60, on_change=None):
        v = self.var(key, default)
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(parent, textvariable=v, width=width).grid(row=row, column=1, sticky="we", pady=3)

        def browse():
            initial = v.get()
            initialdir = initial if os.path.isdir(initial) else (os.path.dirname(initial) or None)
            if mode == "dir":
                p = filedialog.askdirectory(parent=self, initialdir=initialdir, title=label)
            else:
                p = filedialog.askopenfilename(parent=self, initialdir=initialdir, title=label,
                                               filetypes=filetypes or [("All files", "*.*")])
            if p:
                v.set(os.path.normpath(p))
                if on_change:
                    on_change(v.get())

        ttk.Button(parent, text="Browse...", command=browse).grid(row=row, column=2, padx=4, pady=3)
        parent.columnconfigure(1, weight=1)
        return v

    def entry_row(self, parent, row, label, key, default, kind=tk.StringVar, width=10, hint=""):
        v = self.var(key, default, kind)
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(parent, textvariable=v, width=width).grid(row=row, column=1, sticky="w", pady=3)
        if hint:
            ttk.Label(parent, text=hint, foreground="#666").grid(row=row, column=2, sticky="w", padx=4)
        return v

    def check_row(self, parent, row, label, key, default, col=0):
        v = self.var(key, default, tk.BooleanVar)
        ttk.Checkbutton(parent, text=label, variable=v).grid(row=row, column=col, columnspan=3, sticky="w", pady=2)
        return v

    def run_button(self, parent, text, command):
        b = ttk.Button(parent, text=text, command=command)
        self.run_buttons.append(b)
        return b

    @staticmethod
    def _num(var, name, cast=float, allow_empty=False, minimum=None):
        raw = str(var.get()).strip()
        if raw == "" and allow_empty:
            return None
        try:
            val = cast(raw)
        except ValueError:
            raise ValueError(f"'{name}' must be a number (got '{raw}').")
        if minimum is not None and val < minimum:
            raise ValueError(f"'{name}' must be at least {minimum}.")
        return val

    # ------------------------------------------------------------------ task runner
    def run_task(self, title, func, on_success=None):
        """Run ``func(stop_event, progress)`` in a background thread."""
        if self.busy:
            messagebox.showwarning(APP_NAME, "Another task is still running.", parent=self)
            return
        self.busy = True
        self.stop_event = threading.Event()
        for b in self.run_buttons:
            b.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.progress.configure(mode="indeterminate")
        self.progress.start(15)
        self.status.configure(text=f"{title}...")
        print(f"\n===== {title} =====")

        def progress(i, total):
            self.events.put(("progress", i, total))

        def worker():
            try:
                result = func(self.stop_event, progress)
                self.events.put(("done", title, result, on_success))
            except StopRequested:
                self.events.put(("stopped", title))
            except Exception as exc:
                traceback.print_exc()
                self.events.put(("error", title, str(exc)))

        threading.Thread(target=worker, daemon=True, name=title).start()

    def request_stop(self):
        self.stop_event.set()
        self.status.configure(text="Stopping...")

    def _finish(self):
        self.busy = False
        self.progress.stop()
        self.progress.configure(mode="determinate", value=0)
        self.stop_btn.configure(state="disabled")
        for b in self.run_buttons:
            b.configure(state="normal")

    def _poll_events(self):
        try:
            while True:
                ev = self.events.get_nowait()
                kind = ev[0]
                if kind == "progress":
                    _, i, total = ev
                    if total:
                        self.progress.stop()
                        self.progress.configure(mode="determinate", maximum=total, value=i)
                elif kind == "status":
                    self.status.configure(text=ev[1])
                elif kind == "done":
                    _, title, result, cb = ev
                    self._finish()
                    self.status.configure(text=f"{title}: finished.")
                    if cb:
                        cb(result)
                elif kind == "stopped":
                    self._finish()
                    self.status.configure(text=f"{ev[1]}: stopped by user.")
                    print(f"{ev[1]} stopped by user.")
                elif kind == "error":
                    _, title, msg = ev
                    self._finish()
                    self.status.configure(text=f"{title}: failed.")
                    messagebox.showerror(APP_NAME, f"{title} failed:\n\n{msg}", parent=self)
        except queue.Empty:
            pass
        self.demo_video.refresh()
        self.exp_video.refresh()
        self.after(40, self._poll_events)

    def on_close(self):
        if self.busy and not messagebox.askyesno(APP_NAME, "A task is still running. Quit anyway?", parent=self):
            return
        self.stop_event.set()
        self._save_settings()
        self.destroy()

    # ------------------------------------------------------------------ tab 1
    def _build_organize_tab(self):
        tab = self._tab("1 · Prepare dataset",
                        "Converts an annotated dataset exported from CVAT (format 'Ultralytics YOLO Detection 1.0') "
                        "into the folder structure needed for training, and splits it into train / validation / "
                        "(optional) test sets. The CVAT dataset folder is modified IN PLACE - keep a copy of the "
                        "original export.")
        f = ttk.Frame(tab)
        f.pack(fill="x")

        def dataset_chosen(path):
            if not self.vars["org_test"].get():
                self.vars["org_test"].set(os.path.join(os.path.dirname(path), "test_sets"))

        self.path_row(f, 0, "CVAT dataset folder\n(contains labels/, data.yaml, train.txt)", "org_data",
                      on_change=dataset_chosen)
        self.path_row(f, 1, "Images folder", "org_images")
        self.path_row(f, 2, "Where to put the test set", "org_test")

        o = ttk.LabelFrame(tab, text="Split", padding=8)
        o.pack(fill="x", pady=8)
        self.check_row(o, 0, "Split off a test set (kept aside to evaluate the final model)", "org_split_test", True)
        self.entry_row(o, 1, "   Test fraction", "org_test_size", "0.2", hint="0.2 = 20 % of all images")
        self.check_row(o, 2, "Split off a validation set (used during training - recommended)", "org_split_val", True)
        self.entry_row(o, 3, "   Validation fraction", "org_val_size", "0.1", hint="of all images; 0.1 = 10 %")
        self.check_row(o, 4, "Split per individual (individual = file name part before the first '_')",
                       "org_group", False)
        self.check_row(o, 5, "Remove CVAT's train.txt afterwards", "org_remove_txt", True)
        self.entry_row(o, 6, "Random seed", "org_seed", "23", hint="same seed = same split; empty = random")

        b = ttk.Frame(tab)
        b.pack(fill="x", pady=6)
        self.run_button(b, "Prepare dataset", self.start_organize).pack(side="left")

    def start_organize(self):
        from ..core.organize import OrganizeConfig, organize, validate
        v = self.vars
        try:
            cfg = OrganizeConfig(
                data_location=v["org_data"].get().strip(),
                images_location=v["org_images"].get().strip(),
                test_location=v["org_test"].get().strip() or "test_sets",
                split_test=v["org_split_test"].get(), split_val=v["org_split_val"].get(),
                test_size=self._num(v["org_test_size"], "Test fraction"),
                val_size=self._num(v["org_val_size"], "Validation fraction"),
                group_individuals=v["org_group"].get(), remove_traintxt=v["org_remove_txt"].get(),
                seed=self._num(v["org_seed"], "Random seed", int, allow_empty=True))
            validate(cfg)
        except Exception as exc:
            messagebox.showerror(APP_NAME, str(exc), parent=self)
            return
        if not messagebox.askokcancel(APP_NAME, f"The folder\n{cfg.data_location}\nwill be re-organised in "
                                      "place (label files are moved). Continue?", parent=self):
            return

        def done(summary):
            self.vars["ft_data"].set(summary["dataset"])
            if summary.get("test_folder"):
                self.vars["ft_test_yaml"].set(os.path.join(summary["test_folder"], "data.yaml"))
            messagebox.showinfo(APP_NAME, f"Dataset ready.\n\ntrain: {summary['train']}\nval: {summary['val']}\n"
                                f"test: {summary['test']}\n\nThe paths were filled in on tab 2.", parent=self)

        self.run_task("Prepare dataset",
                      lambda stop, prog: organize(cfg, print, prog, stop), done)

    # ------------------------------------------------------------------ tab 2
    def _build_finetune_tab(self):
        tab = self._tab("2 · Fine-tune model",
                        "Fine-tunes a YOLO model on the prepared dataset. As base model choose a .pt file - a model "
                        "fine-tuned earlier, or a pre-trained Ultralytics model (you can also just type e.g. "
                        "yolo11n.pt, it is downloaded automatically). Training on a CPU is slow; a CUDA GPU (or "
                        "Apple Silicon, device 'mps') is much faster.")
        f = ttk.Frame(tab)
        f.pack(fill="x")
        self.path_row(f, 0, "Base model (.pt)", "ft_model", "file", MODEL_TYPES, "yolo11n.pt")
        self.path_row(f, 1, "Prepared dataset folder\n(contains data.yaml)", "ft_data")
        self.path_row(f, 2, "Test set data.yaml (optional)", "ft_test_yaml", "file", YAML_TYPES)
        self.path_row(f, 3, "Output folder for models", "ft_out", default=str(WORK_DIR / "models"))

        o = ttk.LabelFrame(tab, text="Training", padding=8)
        o.pack(fill="x", pady=8)
        self.entry_row(o, 0, "Epochs", "ft_epochs", "10")
        self.entry_row(o, 1, "Image size", "ft_imgsz", "640")
        self.entry_row(o, 2, "Early-stopping patience", "ft_patience", "5", hint="epochs without improvement")
        self.entry_row(o, 3, "Data-loader workers", "ft_workers", "2")
        v = self.var("ft_device", "auto")
        ttk.Label(o, text="Device").grid(row=4, column=0, sticky="w", pady=3)
        ttk.Combobox(o, textvariable=v, values=["auto", "cpu", "0", "mps"], width=8).grid(row=4, column=1, sticky="w")
        ttk.Label(o, text="auto = GPU if available; 0 = first CUDA GPU; mps = Apple Silicon",
                  foreground="#666").grid(row=4, column=2, sticky="w", padx=4)

        b = ttk.Frame(tab)
        b.pack(fill="x", pady=6)
        self.run_button(b, "Start training", self.start_finetune).pack(side="left")

    def start_finetune(self):
        from ..core.finetune import FinetuneConfig, finetune
        v = self.vars
        try:
            device = v["ft_device"].get().strip()
            cfg = FinetuneConfig(
                model=v["ft_model"].get().strip(), data_dir=v["ft_data"].get().strip(),
                output_dir=v["ft_out"].get().strip(), test_yaml=v["ft_test_yaml"].get().strip(),
                epochs=self._num(v["ft_epochs"], "Epochs", int, minimum=1),
                imgsz=self._num(v["ft_imgsz"], "Image size", int, minimum=32),
                patience=self._num(v["ft_patience"], "Patience", int, minimum=0),
                workers=self._num(v["ft_workers"], "Workers", int, minimum=0),
                device="" if device == "auto" else device)
            if not cfg.data_dir or not os.path.isfile(os.path.join(cfg.data_dir, "data.yaml")):
                raise ValueError("Choose the prepared dataset folder (it must contain data.yaml).")
            if not cfg.output_dir:
                raise ValueError("Choose an output folder.")
        except Exception as exc:
            messagebox.showerror(APP_NAME, str(exc), parent=self)
            return

        def done(out_dir):
            model = str(Path(out_dir) / "model.pt")
            self.vars["demo_model"].set(model)
            self.vars["exp_model"].set(model)
            messagebox.showinfo(APP_NAME, f"Training finished.\n\nModel: {model}\n\n"
                                "It was selected on tabs 3 and 4.", parent=self)

        self.run_task("Fine-tune model", lambda stop, prog: finetune(cfg, print, prog, stop), done)

    # ------------------------------------------------------------------ tab 3
    def _build_demo_tab(self):
        tab = self._tab("3 · Demo video",
                        "Optional: runs the model on a recorded video and writes a copy with the detections drawn "
                        "in - handy to check how well a model works before using it in an experiment.")
        top = ttk.Frame(tab)
        top.pack(fill="both", expand=True)
        left = ttk.Frame(top)
        left.pack(side="left", fill="y", padx=(0, 10))
        f = ttk.Frame(left)
        f.pack(fill="x")
        self.path_row(f, 0, "Video", "demo_video", "file", VIDEO_TYPES, width=40)
        self.path_row(f, 1, "Model (.pt)", "demo_model", "file", MODEL_TYPES, width=40)
        self.path_row(f, 2, "Output folder", "demo_out", default=str(WORK_DIR / "demo_videos"), width=40)

        o = ttk.LabelFrame(left, text="Options", padding=8)
        o.pack(fill="x", pady=8)
        self.entry_row(o, 0, "Class names", "demo_classes", "", width=20, hint="space separated; empty = from model")
        self.entry_row(o, 1, "Max. subjects per frame", "demo_subjects", "1", hint="empty = no limit")
        self.entry_row(o, 2, "Max. frames", "demo_frames", "2000", hint="empty = whole video")
        self.check_row(o, 3, "Filter detections with background subtraction", "demo_bg", True)
        self.check_row(o, 4, "Save detection coordinates (.txt)", "demo_coords", False)
        self.entry_row(o, 5, "Confidence threshold", "demo_conf", "0.01")
        self.entry_row(o, 6, "IoU threshold", "demo_iou", "0.25")
        self.entry_row(o, 7, "Background warm-up frames", "demo_warmup", "30")
        self.entry_row(o, 8, "Foreground pixel ratio", "demo_fg", "0.05")
        self.entry_row(o, 9, "Image size", "demo_imgsz", "640")
        self.run_button(left, "Create demo video", self.start_demo).pack(anchor="w", pady=6)

        self.demo_video = VideoPanel(top, "Preview appears here while processing")
        self.demo_video.pack(side="left", fill="both", expand=True)

    def start_demo(self):
        from ..core.demo import DemoConfig, run_demo
        v = self.vars
        try:
            cfg = DemoConfig(
                video_path=v["demo_video"].get().strip(), model=v["demo_model"].get().strip(),
                output_dir=v["demo_out"].get().strip(), class_names=v["demo_classes"].get().split(),
                nr_subjects=self._num(v["demo_subjects"], "Max. subjects", int, True, 1),
                nr_frames=self._num(v["demo_frames"], "Max. frames", int, True, 1),
                use_bg_detection=v["demo_bg"].get(), save_coordinates=v["demo_coords"].get(),
                conf_thresh=self._num(v["demo_conf"], "Confidence"), iou_thresh=self._num(v["demo_iou"], "IoU"),
                warmup_frames=self._num(v["demo_warmup"], "Warm-up frames", int, minimum=0),
                foreground_pixel_ratio_thresh=self._num(v["demo_fg"], "Foreground ratio"),
                img_size=self._num(v["demo_imgsz"], "Image size", int, minimum=32))
            if not os.path.isfile(cfg.video_path):
                raise ValueError("Choose a video file.")
            if not cfg.output_dir:
                raise ValueError("Choose an output folder.")
        except Exception as exc:
            messagebox.showerror(APP_NAME, str(exc), parent=self)
            return
        self.run_task("Demo video",
                      lambda stop, prog: run_demo(cfg, print, prog, stop, self.demo_video.submit),
                      lambda out: messagebox.showinfo(APP_NAME, f"Demo video saved:\n{out}", parent=self))

    # ------------------------------------------------------------------ tab 4
    def _build_experiment_tab(self):
        tab = self._tab("4 · Place preference",
                        "Live experiment: draw up to 7 zones on the camera image. While the animal is inside a "
                        "zone, that zone's sound plays; outside all zones it is silent. Time spent in each zone is "
                        "logged.")
        top = ttk.Frame(tab)
        top.pack(fill="both", expand=True)
        sf = ScrollFrame(top, fit_width=True)
        sf.canvas.configure(height=300)
        sf.pack(side="left", fill="y", padx=(0, 10))
        left = sf.inner

        f = ttk.Frame(left)
        f.pack(fill="x")
        self.entry_row(f, 0, "Subject ID", "exp_subject", "m_tab_01", width=16, hint="sex_name_session")
        self.path_row(f, 1, "Model (.pt)", "exp_model", "file", MODEL_TYPES, width=28)
        ttk.Label(f, text="Camera / video").grid(row=2, column=0, sticky="w", pady=3)
        src = self.var("exp_source", "0")
        ttk.Combobox(f, textvariable=src, values=["0", "1", "2", "3"], width=26).grid(row=2, column=1, sticky="we")

        def pick_video():
            p = filedialog.askopenfilename(parent=self, filetypes=VIDEO_TYPES, title="Test with a video file")
            if p:
                src.set(os.path.normpath(p))
        ttk.Button(f, text="File...", command=pick_video).grid(row=2, column=2, padx=4)
        ttk.Label(f, text="0, 1, ... = camera number; or a video file to test the set-up",
                  foreground="#666").grid(row=3, column=1, columnspan=2, sticky="w")
        self.path_row(f, 4, "Output folder", "exp_out", default=str(WORK_DIR / "outputs"), width=28)

        z = ttk.LabelFrame(left, text="Zones", padding=8)
        z.pack(fill="x", pady=6)
        self.roi_label = ttk.Label(z)
        self.roi_label.grid(row=0, column=0, columnspan=3, sticky="w")
        self.run_button(z, "Grab frame & draw zones...", self.draw_zones).grid(row=1, column=0, pady=4, sticky="w")
        ttk.Button(z, text="Load...", command=self.load_zones).grid(row=1, column=1, padx=4)
        ttk.Button(z, text="Save...", command=self.save_zones).grid(row=1, column=2)
        self._update_roi_label()

        s = ttk.LabelFrame(left, text="Session", padding=8)
        s.pack(fill="x", pady=6)
        self.entry_row(s, 0, "Duration (s)", "exp_timeout", "308")
        self.entry_row(s, 1, "YOLO every N frames", "exp_detect", "10", hint="tracker in between")
        self.entry_row(s, 2, "YOLO image size", "exp_imgsz", "512")
        self.check_row(s, 3, "Use GPU (CUDA) if available", "exp_gpu", True)
        self.check_row(s, 4, "Record annotated video", "exp_record", True)
        ttk.Label(s, text="Volume").grid(row=5, column=0, sticky="w")
        ttk.Scale(s, from_=0.0, to=1.0, variable=self.var("exp_volume", 1.0, tk.DoubleVar),
                  length=160).grid(row=5, column=1, columnspan=2, sticky="w")

        st = ttk.LabelFrame(left, text="Sound", padding=8)
        st.pack(fill="x", pady=6)
        mode = self.var("exp_mode", "adaptive")
        ttk.Radiobutton(st, text="Adaptive AM tones (Bayesian optimisation)", value="adaptive", variable=mode,
                        command=self._update_mode).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Radiobutton(st, text="One audio file per zone", value="files", variable=mode,
                        command=self._update_mode).grid(row=1, column=0, columnspan=3, sticky="w")

        self.adaptive_frame = a = ttk.Frame(st)
        a.grid(row=2, column=0, columnspan=3, sticky="we", pady=4)
        self.entry_row(a, 0, "Round length (s)", "exp_round", "30", hint="new stimuli after each round")
        self.entry_row(a, 1, "Carrier frequency (Hz)", "exp_carrier", "440")
        self.entry_row(a, 2, "Mod. frequency min (Hz)", "exp_fmin", "2")
        self.entry_row(a, 3, "Mod. frequency max (Hz)", "exp_fmax", "200")
        self.entry_row(a, 4, "Mod. depth min", "exp_dmin", "0")
        self.entry_row(a, 5, "Mod. depth max", "exp_dmax", "1")
        self.entry_row(a, 6, "Random initial points", "exp_ninit", "4")
        self.entry_row(a, 7, "Noise burst at change (s)", "exp_burst", "1.0", hint="0 = off")

        self.files_frame = ff = ttk.Frame(st)
        ff.grid(row=3, column=0, columnspan=3, sticky="we", pady=4)
        for i in range(1, 8):
            self.path_row(ff, i - 1, f"Zone {i}", f"exp_audio_{i}", "file", AUDIO_TYPES, width=22)
        self.check_row(ff, 8, "Loop the sound while the animal stays in the zone", "exp_loop", True)
        ttk.Label(ff, text="Leave a zone empty for silence. wav, ogg, mp3 or flac.",
                  foreground="#666").grid(row=9, column=0, columnspan=3, sticky="w")
        self._update_mode()

        b = ttk.Frame(left)
        b.pack(fill="x", pady=8)
        self.run_button(b, "Start session", self.start_experiment).pack(side="left")
        ttk.Label(b, text="Stop: button at the bottom right of the window", foreground="#666").pack(side="left", padx=8)

        self.exp_video = VideoPanel(top, "Live video appears here during a session")
        self.exp_video.pack(side="left", fill="both", expand=True)

    def _update_mode(self):
        if self.vars["exp_mode"].get() == "files":
            self.adaptive_frame.grid_remove()
            self.files_frame.grid()
        else:
            self.files_frame.grid_remove()
            self.adaptive_frame.grid()

    def _update_roi_label(self):
        if self.rois:
            txt = f"{len(self.rois)} zone(s): " + "; ".join(f"{i}: {w}x{h} at ({x},{y})"
                                                            for i, (x, y, w, h) in enumerate(self.rois, 1))
        else:
            txt = "No zones defined yet."
        self.roi_label.configure(text=txt, wraplength=420)

    def draw_zones(self):
        from ..core.experiment import grab_frame
        from .roi_selector import ask_rois
        self.status.configure(text="Grabbing a frame...")
        self.update_idletasks()
        try:
            frame = grab_frame(self.vars["exp_source"].get())
        except Exception as exc:
            messagebox.showerror(APP_NAME, str(exc), parent=self)
            return
        finally:
            self.status.configure(text="Ready.")
        rois = ask_rois(self, frame, self.rois)
        if rois is not None:
            self.rois = rois
            self._update_roi_label()
            self._save_settings()

    def save_zones(self):
        if not self.rois:
            messagebox.showinfo(APP_NAME, "No zones to save.", parent=self)
            return
        p = filedialog.asksaveasfilename(parent=self, defaultextension=".json", filetypes=[("Zones", "*.json")])
        if p:
            Path(p).write_text(json.dumps({"rois": self.rois}, indent=2), encoding="utf-8")

    def load_zones(self):
        p = filedialog.askopenfilename(parent=self, filetypes=[("Zones", "*.json"), ("All files", "*.*")])
        if not p:
            return
        try:
            data = json.loads(Path(p).read_text(encoding="utf-8"))
            # Accept our own files and the *_zones.json written by a session.
            rois = data.get("rois") or data.get("config", {}).get("rois")
            self.rois = [tuple(int(v) for v in r) for r in rois][:7]
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Could not read zones: {exc}", parent=self)
            return
        self._update_roi_label()

    def start_experiment(self):
        from ..core.common import validate_subject_id
        from ..core.experiment import ExperimentConfig, ExperimentSession
        v = self.vars
        try:
            validate_subject_id(v["exp_subject"].get())
            if not self.rois:
                raise ValueError("Draw the zones first (Grab frame & draw zones).")
            if not v["exp_model"].get().strip():
                raise ValueError("Choose a model.")
            cfg = ExperimentConfig(
                subject_id=v["exp_subject"].get().strip(), model=v["exp_model"].get().strip(),
                source=v["exp_source"].get().strip(), rois=list(self.rois),
                output_dir=v["exp_out"].get().strip() or str(WORK_DIR / "outputs"),
                timeout_s=self._num(v["exp_timeout"], "Duration", minimum=1),
                detect_interval=self._num(v["exp_detect"], "YOLO every N frames", int, minimum=1),
                img_size=self._num(v["exp_imgsz"], "YOLO image size", int, minimum=32),
                use_gpu=v["exp_gpu"].get(), record_video=v["exp_record"].get(),
                volume=float(v["exp_volume"].get()), stimulus_mode=v["exp_mode"].get(),
                round_duration_s=self._num(v["exp_round"], "Round length", minimum=1),
                carrier_freq=self._num(v["exp_carrier"], "Carrier frequency", minimum=1),
                fmod_min=self._num(v["exp_fmin"], "Mod. frequency min"),
                fmod_max=self._num(v["exp_fmax"], "Mod. frequency max"),
                depth_min=self._num(v["exp_dmin"], "Mod. depth min", minimum=0),
                depth_max=self._num(v["exp_dmax"], "Mod. depth max"),
                n_initial_points=self._num(v["exp_ninit"], "Random initial points", int, minimum=1),
                noise_burst_s=self._num(v["exp_burst"], "Noise burst", minimum=0),
                audio_files={i: v[f"exp_audio_{i}"].get().strip() for i in range(1, 8)
                             if v[f"exp_audio_{i}"].get().strip()},
                loop_audio=v["exp_loop"].get())
            if cfg.fmod_min >= cfg.fmod_max or cfg.depth_min >= cfg.depth_max or cfg.depth_max > 1:
                raise ValueError("Check the modulation ranges (min < max, depth between 0 and 1).")
        except Exception as exc:
            messagebox.showerror(APP_NAME, str(exc), parent=self)
            return
        self._save_settings()
        session = ExperimentSession(cfg, log=print, preview=self.exp_video.submit,
                                    status=lambda t: self.events.put(("status", t)))

        def run(stop, prog):
            session.stop_event = stop
            return session.run()

        self.run_task("Place-preference session", run, self._experiment_done)

    def _experiment_done(self, result):
        totals = result["zone_totals"]
        lines = "\n".join(f"Zone {z}: {t:.1f} s" for z, t in totals.items())
        messagebox.showinfo(APP_NAME, f"Session finished.\n\n{lines}\n\nResults: {result['results_dir']}", parent=self)


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    # Ultralytics downloads models/fonts relative to the current folder; inside a
    # macOS .app bundle that would be the read-only "/".
    os.chdir(WORK_DIR)
    app = App()
    app.mainloop()
