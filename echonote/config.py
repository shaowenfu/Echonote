"""User configuration, stored as TOML next to the log file."""

from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

APP_NAME = "EchoNote"


def config_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / APP_NAME


def config_path() -> Path:
    return config_dir() / "config.toml"


@dataclass
class Config:
    # Recognition
    language: str = "zh"  # "zh", "en", ... or "auto"
    model: str = "small"  # tiny / base / small / medium / large-v3
    device: str = "auto"  # auto / cpu / cuda
    initial_prompt: str = "以下是普通话的句子，使用简体中文和标点符号。"
    # Notes
    notes_dir: str = ""  # empty = Documents/EchoNote
    wake_word: str = ""  # if set, only sentences starting with it are kept
    save_audio: bool = False
    # Voice detection
    vad_threshold: float = 0.5
    silence_ms: int = 800
    min_speech_ms: int = 400
    pre_roll_ms: int = 500
    max_segment_s: int = 30
    input_device: str = ""  # empty = system default; else device name or index

    def resolved_notes_dir(self) -> Path:
        if self.notes_dir:
            return Path(self.notes_dir).expanduser()
        return Path.home() / "Documents" / APP_NAME


DEFAULT_FILE = """\
# EchoNote 配置。修改后重启 EchoNote 生效。

# 识别语言："zh"、"en" …… 或 "auto"（自动判断，稍慢，短句容易判错）
language = "zh"
# 模型：tiny / base / small / medium / large-v3。越大越准，也越慢、越占内存
model = "small"
# 运算设备：auto（有 NVIDIA 显卡就用）/ cpu / cuda
device = "auto"
# 提示词，引导输出风格（简体、带标点）。language 不是 zh 时建议清空
initial_prompt = "以下是普通话的句子，使用简体中文和标点符号。"

# 笔记文件夹，留空 = 文档\\EchoNote
notes_dir = ""
# 口令：留空 = 所有话都记；填了（如 "记一下"）则只记以它开头的句子
wake_word = ""
# 是否同时保存每段录音（wav），默认不保存
save_audio = false

# 语音检测灵敏度 0~1，越大越不容易误触发
vad_threshold = 0.5
# 停顿多久算一句话结束（毫秒）
silence_ms = 800
# 短于这个时长的声音忽略（毫秒）
min_speech_ms = 400
# 麦克风：留空 = 系统默认；也可填设备名的一部分或编号
input_device = ""
"""


def load(path: Path | None = None) -> Config:
    """Load the config, creating a commented default file on first run."""
    path = path or config_path()
    if not path.exists():
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(DEFAULT_FILE, encoding="utf-8")
        except OSError:
            pass
        return Config()
    with path.open("rb") as f:
        data = tomllib.load(f)
    cfg = Config()
    for field in fields(Config):
        if field.name not in data:
            continue
        value = data[field.name]
        default = getattr(cfg, field.name)
        if isinstance(default, bool):
            ok = isinstance(value, bool)
        elif isinstance(default, (int, float)):
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        else:
            # input_device may be written as a bare number
            ok = isinstance(value, (str, int))
            value = str(value)
        if not ok:
            raise ValueError(f"配置项 {field.name} 的类型不对：{value!r}")
        setattr(cfg, field.name, type(default)(value))
    return cfg
