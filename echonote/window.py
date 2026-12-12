"""The main window: status line plus today's notes, newest at the bottom."""

from __future__ import annotations

import queue
import tkinter as tk
from collections.abc import Callable
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

from . import engine
from .tray import COLORS, LABELS


class Window:
    def __init__(self, on_toggle_pause: Callable[[], None], on_open_folder: Callable[[], None]):
        self.root = tk.Tk()
        self.root.title("EchoNote")
        self.root.geometry("520x420")
        self.root.minsize(360, 240)
        # Closing the window keeps EchoNote running in the tray.
        self.root.protocol("WM_DELETE_WINDOW", self.hide)
        self._tasks: queue.Queue = queue.Queue()

        bar = ttk.Frame(self.root, padding=(10, 8))
        bar.pack(fill="x")
        self._dot = tk.Canvas(bar, width=14, height=14, highlightthickness=0)
        self._dot.pack(side="left")
        self._dot_id = self._dot.create_oval(1, 1, 13, 13, outline="")
        self._status = ttk.Label(bar, text="")
        self._status.pack(side="left", padx=8)
        ttk.Button(bar, text="笔记文件夹", command=on_open_folder).pack(side="right")
        self._pause = ttk.Button(bar, text="暂停", command=on_toggle_pause)
        self._pause.pack(side="right", padx=6)

        self._text = ScrolledText(
            self.root, wrap="char", font=("Microsoft YaHei UI", 11), padx=10, pady=8,
            borderwidth=0, state="disabled",
        )
        self._text.pack(fill="both", expand=True)
        self._text.tag_configure("time", foreground="#888888")

        ttk.Label(
            self.root, text="关闭窗口后仍在托盘里继续听；在托盘图标上右键可退出。",
            foreground="#888888", padding=(10, 4),
        ).pack(fill="x")
        self.root.after(100, self._drain)

    def call(self, fn: Callable[[], None]) -> None:
        """Run fn on the UI thread. Safe from any thread."""
        self._tasks.put(fn)

    def _drain(self) -> None:
        while True:
            try:
                self._tasks.get_nowait()()
            except queue.Empty:
                break
        self.root.after(100, self._drain)

    def show(self) -> None:
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def hide(self) -> None:
        self.root.withdraw()

    def set_state(self, state: str, detail: str = "") -> None:
        color = "#%02x%02x%02x" % COLORS.get(state, COLORS[engine.PAUSED])
        self._dot.itemconfigure(self._dot_id, fill=color)
        label = LABELS.get(state, "")
        self._status.configure(text=f"{label}  {detail}" if detail else label)
        self._pause.configure(text="继续" if state == engine.PAUSED else "暂停")

    def add_line(self, line: str) -> None:
        """Add a note line as written in the file: '- HH:MM:SS text'."""
        stamp, _, text = line.removeprefix("- ").partition(" ")
        self._text.configure(state="normal")
        self._text.insert("end", stamp + "  ", "time")
        self._text.insert("end", text + "\n")
        self._text.configure(state="disabled")
        self._text.see("end")

    def run(self) -> None:
        self.root.mainloop()
