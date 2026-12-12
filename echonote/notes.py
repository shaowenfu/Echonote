"""Notes on disk: one Markdown file per day, one line per note."""

from __future__ import annotations

import threading
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import SAMPLE_RATE


@dataclass
class Note:
    when: datetime
    text: str

    def line(self) -> str:
        return f"- {self.when:%H:%M:%S} {self.text}"


class NoteStore:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self._lock = threading.Lock()

    def path_for(self, day: datetime | None = None) -> Path:
        day = day or datetime.now()
        return self.directory / f"{day:%Y-%m-%d}.md"

    def append(self, text: str, when: datetime | None = None) -> Note:
        note = Note(when or datetime.now(), " ".join(text.split()))
        path = self.path_for(note.when)
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            new = not path.exists()
            with path.open("a", encoding="utf-8", newline="\n") as f:
                if new:
                    f.write(f"# {note.when:%Y-%m-%d}\n\n")
                f.write(note.line() + "\n")
        return note

    def today_lines(self) -> list[str]:
        path = self.path_for()
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        return [line for line in lines if line.startswith("- ")]

    def save_audio(self, audio: np.ndarray, when: datetime) -> Path:
        folder = self.directory / "audio"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{when:%Y-%m-%d_%H-%M-%S}.wav"
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(pcm.tobytes())
        return path
