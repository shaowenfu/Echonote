"""System tray icon. Its colour shows whether EchoNote is listening."""

from __future__ import annotations

from collections.abc import Callable

from . import autostart, engine

COLORS = {
    engine.LOADING: (90, 140, 230),
    engine.LISTENING: (60, 180, 90),
    engine.SPEAKING: (235, 80, 70),
    engine.PAUSED: (150, 150, 150),
    engine.MIC_ERROR: (235, 180, 40),
}
LABELS = {
    engine.LOADING: "正在加载识别模型…",
    engine.LISTENING: "正在听",
    engine.SPEAKING: "听到你在说话…",
    engine.PAUSED: "已暂停（麦克风已关闭）",
    engine.MIC_ERROR: "麦克风打不开",
}


def make_image(state: str):
    from PIL import Image, ImageDraw

    size = 64
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((4, 4, size - 4, size - 4), fill=COLORS.get(state, COLORS[engine.PAUSED]))
    # A small white microphone shape.
    draw.rounded_rectangle((25, 14, 39, 38), radius=7, fill="white")
    draw.arc((19, 22, 45, 46), start=0, end=180, fill="white", width=3)
    draw.line((32, 46, 32, 52), fill="white", width=3)
    return image


class Tray:
    def __init__(
        self,
        is_paused: Callable[[], bool],
        on_show: Callable[[], None],
        on_toggle_pause: Callable[[], None],
        on_open_today: Callable[[], None],
        on_open_folder: Callable[[], None],
        on_open_config: Callable[[], None],
        on_quit: Callable[[], None],
    ):
        import pystray
        from pystray import Menu, MenuItem

        items = [
            MenuItem("显示 EchoNote", lambda: on_show(), default=True),
            MenuItem("暂停监听", lambda: on_toggle_pause(), checked=lambda item: is_paused()),
            Menu.SEPARATOR,
            MenuItem("打开今天的笔记", lambda: on_open_today()),
            MenuItem("打开笔记文件夹", lambda: on_open_folder()),
            MenuItem("打开配置文件", lambda: on_open_config()),
        ]
        if autostart.supported():
            items.append(
                MenuItem(
                    "开机自动启动",
                    lambda: autostart.set_enabled(not autostart.is_enabled()),
                    checked=lambda item: autostart.is_enabled(),
                )
            )
        items += [Menu.SEPARATOR, MenuItem("退出", lambda: on_quit())]
        self.icon = pystray.Icon(
            "EchoNote", make_image(engine.LOADING), "EchoNote", menu=Menu(*items)
        )

    def run_in_thread(self) -> None:
        import threading

        threading.Thread(target=self.icon.run, name="tray", daemon=True).start()

    def set_state(self, state: str) -> None:
        self.icon.icon = make_image(state)
        self.icon.title = f"EchoNote - {LABELS.get(state, '')}"
        self.icon.update_menu()

    def stop(self) -> None:
        self.icon.stop()
