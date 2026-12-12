"""EchoNote entry point."""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import config as config_mod
from . import engine as engine_mod
from .engine import Engine
from .notes import NoteStore
from .transcriber import Transcriber
from .vad import SileroVAD


def _setup_logging() -> None:
    handlers: list[logging.Handler] = []
    try:
        config_mod.config_dir().mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(
                config_mod.config_dir() / "echonote.log",
                maxBytes=500_000, backupCount=1, encoding="utf-8",
            )
        )
    except OSError:
        pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers or None,
    )
    for noisy in ("httpx", "httpx2", "httpcore", "huggingface_hub", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _open(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(str(path))  # noqa: S606
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


def _already_running() -> bool:
    """True if another EchoNote holds the named mutex (Windows only)."""
    if sys.platform != "win32":
        return False
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # Kept in a global so the mutex lives as long as the process.
    global _mutex
    _mutex = kernel32.CreateMutexW(None, False, "EchoNote.SingleInstance")
    return ctypes.get_last_error() == 183  # ERROR_ALREADY_EXISTS


def run_file(cfg, store: NoteStore, wav: str) -> int:
    """Run a wav file through the pipeline and print the notes."""
    from .audio import WavFileSource

    def show(note):
        print(note.line(), flush=True)

    eng = Engine(cfg, WavFileSource(wav), SileroVAD(), Transcriber(cfg), store, on_note=show)
    eng.start()
    eng.join()
    if eng.model_error:
        print(f"模型加载失败：{eng.model_error}", file=sys.stderr)
        return 1
    return 0


def run_gui(cfg, store: NoteStore, minimized: bool, exit_after: float = 0) -> int:
    from .audio import MicSource
    from .tray import Tray
    from .window import Window

    source = MicSource(cfg.input_device)
    transcriber = Transcriber(cfg)
    eng = Engine(cfg, source, SileroVAD(), transcriber, store)

    def toggle_pause():
        eng.set_paused(not eng.paused)

    def open_today():
        path = store.path_for()
        _open(path if path.exists() else store.directory)

    def open_folder():
        store.directory.mkdir(parents=True, exist_ok=True)
        _open(store.directory)

    window = Window(on_toggle_pause=toggle_pause, on_open_folder=open_folder)

    def quit_app():
        eng.stop()
        tray.stop()
        window.call(window.root.destroy)

    tray = Tray(
        is_paused=lambda: eng.paused,
        on_show=lambda: window.call(window.show),
        on_toggle_pause=toggle_pause,
        on_open_today=open_today,
        on_open_folder=open_folder,
        on_open_config=lambda: _open(config_mod.config_path()),
        on_quit=quit_app,
    )

    def on_state(state: str) -> None:
        detail = ""
        if state == engine_mod.LOADING:
            detail = eng.model_error or "（第一次运行需要下载模型，请稍等）"
        elif state == engine_mod.MIC_ERROR:
            detail = source.error or ""
        elif state == engine_mod.LISTENING:
            detail = f"（{cfg.model} / {transcriber.device}）"
        window.call(lambda: window.set_state(state, detail))
        tray.set_state(state)

    eng.on_state = on_state
    eng.on_note = lambda note: window.call(lambda: window.add_line(note.line()))

    for line in store.today_lines():
        window.add_line(line)
    window.set_state(engine_mod.LOADING)
    if minimized:
        window.hide()
    errors: list[str] = []

    def on_ui_error(exc_type, exc, tb):
        logging.getLogger(__name__).error("UI error", exc_info=(exc_type, exc, tb))
        errors.append(repr(exc))

    window.root.report_callback_exception = on_ui_error
    if exit_after:
        window.root.after(int(exit_after * 1000), quit_app)
    tray.run_in_thread()
    eng.start()
    window.run()
    if exit_after:
        logging.getLogger(__name__).info(
            "self-test finished: model_ready=%s model_error=%s ui_errors=%s",
            eng.model_ready, eng.model_error, errors,
        )
        return 0 if eng.model_ready and not errors else 1
    return 0


def main(argv: list[str] | None = None) -> int:
    # A windowed .exe has no console; libraries that print would crash.
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))

    parser = argparse.ArgumentParser(prog="echonote", description="EchoNote：说出来就记下来")
    parser.add_argument("--minimized", action="store_true", help="启动后只显示托盘图标")
    parser.add_argument("--wav", metavar="FILE", help="不用麦克风，改为识别一个 wav 文件（测试用）")
    parser.add_argument("--model", help="临时指定模型，覆盖配置文件")
    parser.add_argument("--exit-after", type=float, default=0, metavar="SECONDS",
                        help="运行指定秒数后自动退出（自检用）")
    parser.add_argument("--language", help="临时指定语言，覆盖配置文件")
    parser.add_argument("--notes-dir", help="临时指定笔记文件夹，覆盖配置文件")
    args = parser.parse_args(argv)

    _setup_logging()
    try:
        cfg = config_mod.load()
    except Exception as e:
        message = f"配置文件有问题：\n{config_mod.config_path()}\n\n{e}"
        if args.wav:
            print(message, file=sys.stderr)
        else:
            from tkinter import messagebox

            messagebox.showerror("EchoNote", message)
        return 2
    if args.model:
        cfg.model = args.model
    if args.language:
        cfg.language = args.language
        if args.language != "zh":
            cfg.initial_prompt = ""
    if args.notes_dir:
        cfg.notes_dir = args.notes_dir
    store = NoteStore(cfg.resolved_notes_dir())

    if args.wav:
        return run_file(cfg, store, args.wav)
    if _already_running():
        from tkinter import messagebox

        messagebox.showinfo("EchoNote", "EchoNote 已经在运行了，看看右下角的托盘图标。")
        return 0
    return run_gui(cfg, store, args.minimized, args.exit_after)


if __name__ == "__main__":
    sys.exit(main())
