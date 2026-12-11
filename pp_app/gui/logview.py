"""Redirect stdout/stderr (incl. Ultralytics' logger and progress bars) into the GUI."""

from __future__ import annotations

import io
import queue
import re
import sys
import tkinter as tk
from tkinter import ttk

LOG_QUEUE: "queue.Queue[str]" = queue.Queue()
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


class QueueWriter(io.TextIOBase):
    """File-like object that forwards text to LOG_QUEUE (and optionally the real stream)."""

    def __init__(self, original=None):
        self._original = original

    def write(self, s):
        if s:
            LOG_QUEUE.put(s)
            if self._original is not None:
                try:
                    self._original.write(s)
                except Exception:
                    pass
        return len(s)

    def flush(self):
        if self._original is not None:
            try:
                self._original.flush()
            except Exception:
                pass

    def isatty(self):
        return False

    @property
    def encoding(self):
        return "utf-8"


def install_redirect() -> None:
    """Must run before Ultralytics is imported (its logger binds sys.stdout at import).

    In windowed builds on Windows sys.stdout is None; this also prevents
    crashes from libraries that print."""
    sys.stdout = QueueWriter(sys.__stdout__)
    sys.stderr = QueueWriter(sys.__stderr__)


class LogView(ttk.Frame):
    MAX_LINES = 5000

    def __init__(self, master):
        super().__init__(master)
        self.text = tk.Text(self, height=10, wrap="word", state="disabled",
                            font="TkFixedFont", background="#1e1e1e", foreground="#e0e0e0",
                            insertbackground="#e0e0e0")
        sb = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        self.text.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        ttk.Button(self, text="Clear log", command=self.clear).grid(row=1, column=0, sticky="e", pady=2)
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self._pending_cr = False
        self.after(100, self._poll)

    def clear(self):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")

    def _poll(self):
        chunks = []
        try:
            while len(chunks) < 2000:
                chunks.append(LOG_QUEUE.get_nowait())
        except queue.Empty:
            pass
        if chunks:
            self._append(_ANSI.sub("", "".join(chunks)))
        self.after(100, self._poll)

    def _append(self, s: str):
        at_bottom = self.text.yview()[1] > 0.99
        self.text.configure(state="normal")
        # Carriage returns (progress bars) overwrite the current line.
        for part in re.split(r"(\r\n|\r|\n)", s):
            if part in ("\n", "\r\n"):
                self.text.insert("end", "\n")
                self._pending_cr = False
            elif part == "\r":
                self._pending_cr = True
            elif part:
                if self._pending_cr:
                    self.text.delete("end-1c linestart", "end-1c")
                    self._pending_cr = False
                self.text.insert("end", part)
        lines = int(self.text.index("end-1c").split(".")[0])
        if lines > self.MAX_LINES:
            self.text.delete("1.0", f"{lines - self.MAX_LINES}.0")
        self.text.configure(state="disabled")
        if at_bottom:
            self.text.see("end")
