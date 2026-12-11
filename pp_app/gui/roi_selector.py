"""Dialog to draw up to 7 rectangular zones on a camera frame (replaces cv2.selectROIs)."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

COLORS = ["#ff4040", "#40c040", "#4080ff", "#ffb000", "#c040ff", "#00c0c0", "#ff60a0"]


def bgr_to_pil(frame_bgr) -> Image.Image:
    return Image.fromarray(frame_bgr[:, :, ::-1].copy())


class RoiSelector(tk.Toplevel):
    def __init__(self, master, frame_bgr, rois=None, max_rois=7):
        super().__init__(master)
        self.title("Draw zones - drag with the mouse")
        self.transient(master)
        self.max_rois = max_rois
        self.rois = [tuple(r) for r in (rois or [])][:max_rois]
        self.result = None

        img = bgr_to_pil(frame_bgr)
        fh, fw = frame_bgr.shape[:2]
        max_w = max(400, self.winfo_screenwidth() - 150)
        max_h = max(300, self.winfo_screenheight() - 250)
        self.scale = min(1.0, max_w / fw, max_h / fh)
        self.frame_size = (fw, fh)
        disp = img.resize((int(fw * self.scale), int(fh * self.scale)))
        self.photo = ImageTk.PhotoImage(disp)

        self.canvas = tk.Canvas(self, width=disp.width, height=disp.height, cursor="crosshair",
                                highlightthickness=0)
        self.canvas.grid(row=0, column=0, columnspan=5)
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")

        self.info = ttk.Label(self)
        self.info.grid(row=1, column=0, sticky="w", padx=6, pady=6)
        ttk.Button(self, text="Undo last", command=self.undo).grid(row=1, column=1, padx=3)
        ttk.Button(self, text="Clear all", command=self.clear).grid(row=1, column=2, padx=3)
        ttk.Button(self, text="Cancel", command=self.destroy).grid(row=1, column=3, padx=3)
        ttk.Button(self, text="Done", command=self.done).grid(row=1, column=4, padx=6)

        self._start = None
        self._rubber = None
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.bind("<Return>", lambda e: self.done())
        self.bind("<Escape>", lambda e: self.destroy())
        self.bind("<Control-z>", lambda e: self.undo())
        self._redraw()
        try:  # on Linux a grab fails if the window is not mapped yet
            self.wait_visibility()
            self.grab_set()
        except tk.TclError:
            pass
        self.focus_set()

    # coordinates
    def _clamp(self, x, y):
        w, h = self.photo.width(), self.photo.height()
        return min(max(0, x), w - 1), min(max(0, y), h - 1)

    def _press(self, e):
        if len(self.rois) >= self.max_rois:
            self.bell()
            return
        self._start = self._clamp(e.x, e.y)
        self._rubber = self.canvas.create_rectangle(*self._start, *self._start, outline="white", dash=(4, 2), width=2)

    def _drag(self, e):
        if self._start and self._rubber:
            self.canvas.coords(self._rubber, *self._start, *self._clamp(e.x, e.y))

    def _release(self, e):
        if not self._start:
            return
        x0, y0 = self._start
        x1, y1 = self._clamp(e.x, e.y)
        self.canvas.delete(self._rubber)
        self._start = self._rubber = None
        if abs(x1 - x0) < 5 or abs(y1 - y0) < 5:
            return
        s = self.scale
        x, y = int(min(x0, x1) / s), int(min(y0, y1) / s)
        w, h = int(abs(x1 - x0) / s), int(abs(y1 - y0) / s)
        self.rois.append((x, y, w, h))
        self._redraw()

    def _redraw(self):
        self.canvas.delete("roi")
        s = self.scale
        for i, (x, y, w, h) in enumerate(self.rois):
            c = COLORS[i % len(COLORS)]
            self.canvas.create_rectangle(x * s, y * s, (x + w) * s, (y + h) * s, outline=c, width=3, tags="roi")
            self.canvas.create_text(x * s + 6, y * s + 4, text=f"Zone {i + 1}", anchor="nw", fill=c,
                                    font=("TkDefaultFont", 12, "bold"), tags="roi")
        self.info.configure(text=f"{len(self.rois)}/{self.max_rois} zones. Drag to add a zone; "
                                 "zone numbers follow the drawing order.")

    def undo(self):
        if self.rois:
            self.rois.pop()
            self._redraw()

    def clear(self):
        self.rois = []
        self._redraw()

    def done(self):
        self.result = list(self.rois)
        self.destroy()


def ask_rois(master, frame_bgr, rois=None):
    """Show the dialog modally; returns the list of (x, y, w, h) or None if cancelled."""
    dlg = RoiSelector(master, frame_bgr, rois)
    master.wait_window(dlg)
    return dlg.result
