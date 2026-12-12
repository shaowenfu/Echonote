"""Audio sources. Each yields 512-sample float32 frames at 16 kHz mono."""

from __future__ import annotations

import logging
import queue
import sys
import threading
import time
import wave
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from . import FRAME_SAMPLES, SAMPLE_RATE

log = logging.getLogger(__name__)


class MicSource:
    """The microphone. The device is closed while paused, so Windows'
    "microphone in use" indicator goes off, and reopened on errors
    (for example when a headset is unplugged)."""

    def __init__(self, device: str = ""):
        self.device: str | int | None = None
        if device:
            self.device = int(device) if device.isdigit() else device
        self._paused = threading.Event()
        self._stopped = threading.Event()
        self.error: str | None = None  # last open/read failure, for the UI

    def set_paused(self, paused: bool) -> None:
        self._paused.set() if paused else self._paused.clear()

    def stop(self) -> None:
        self._stopped.set()

    def _open(self, q: queue.Queue):
        import sounddevice as sd

        def callback(indata, frames, time_info, status):
            if status.input_overflow:
                log.warning("audio input overflow")
            q.put(indata[:, 0].copy())

        kwargs = dict(
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SAMPLES,
            channels=1,
            dtype="float32",
            device=self.device,
            callback=callback,
        )
        if sys.platform == "win32":
            # WASAPI devices refuse 16 kHz unless asked to convert.
            try:
                stream = sd.InputStream(
                    extra_settings=sd.WasapiSettings(auto_convert=True), **kwargs
                )
                stream.start()
                return stream
            except Exception:
                pass
        stream = sd.InputStream(**kwargs)
        stream.start()
        return stream

    def frames(self) -> Iterator[np.ndarray]:
        while not self._stopped.is_set():
            if self._paused.is_set():
                time.sleep(0.1)
                continue
            q: queue.Queue = queue.Queue()
            try:
                stream = self._open(q)
            except Exception as e:
                self.error = str(e)
                log.error("cannot open microphone: %s", e)
                self._stopped.wait(3)
                continue
            self.error = None
            log.info("microphone opened")
            try:
                while not self._stopped.is_set() and not self._paused.is_set():
                    try:
                        frame = q.get(timeout=1)
                    except queue.Empty:
                        if not stream.active:
                            raise RuntimeError("audio stream stopped")
                        continue
                    if len(frame) == FRAME_SAMPLES:
                        yield frame
            except RuntimeError as e:
                self.error = str(e)
                log.error("microphone error: %s", e)
            finally:
                try:
                    stream.close()
                except Exception:
                    pass
                log.info("microphone closed")


class WavFileSource:
    """A 16 kHz mono 16-bit wav file, for tests and for --wav."""

    def __init__(self, path: str | Path, tail_silence_s: float = 1.5):
        with wave.open(str(path), "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                raise ValueError("wav 文件需要是 16 kHz、单声道、16 位")
            pcm = w.readframes(w.getnframes())
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
        # Trailing silence so the last utterance is closed by the segmenter.
        self.audio = np.concatenate([audio, np.zeros(int(tail_silence_s * SAMPLE_RATE), np.float32)])
        self.error = None

    def set_paused(self, paused: bool) -> None:
        pass

    def stop(self) -> None:
        pass

    def frames(self) -> Iterator[np.ndarray]:
        for i in range(0, len(self.audio) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
            yield self.audio[i : i + FRAME_SAMPLES]
