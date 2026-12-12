"""The pipeline: audio frames -> utterances -> text -> notes."""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from datetime import datetime, timedelta

from . import SAMPLE_RATE
from .config import Config
from .notes import Note, NoteStore
from .segmenter import Segmenter
from .transcriber import apply_wake_word

log = logging.getLogger(__name__)

# States reported to the UI.
LOADING, LISTENING, SPEAKING, PAUSED, MIC_ERROR = "loading", "listening", "speaking", "paused", "mic_error"


class Engine:
    def __init__(
        self,
        cfg: Config,
        source,
        vad,
        transcriber,
        store: NoteStore,
        on_note: Callable[[Note], None] = lambda note: None,
        on_state: Callable[[str], None] = lambda state: None,
    ):
        self.cfg = cfg
        self.source = source
        self.vad = vad
        self.transcriber = transcriber
        self.store = store
        self.on_note = on_note
        self.on_state = on_state
        self.segmenter = Segmenter(
            threshold=cfg.vad_threshold,
            silence_ms=cfg.silence_ms,
            min_speech_ms=cfg.min_speech_ms,
            pre_roll_ms=cfg.pre_roll_ms,
            max_segment_s=cfg.max_segment_s,
        )
        self.paused = False
        self.model_ready = False
        self.model_error: str | None = None
        self._queue: queue.Queue = queue.Queue()
        self._state = ""
        self._reset_needed = False
        self._threads: list[threading.Thread] = []

    # -- control ---------------------------------------------------------

    def start(self) -> None:
        self._threads = [
            threading.Thread(target=self._listen, name="listen", daemon=True),
            threading.Thread(target=self._transcribe, name="transcribe", daemon=True),
        ]
        for t in self._threads:
            t.start()

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        self._reset_needed = True
        self.source.set_paused(paused)
        self._update_state()

    def stop(self) -> None:
        self.source.stop()

    def join(self) -> None:
        """Wait until the source is exhausted and everything is transcribed."""
        for t in self._threads:
            t.join()

    # -- threads ---------------------------------------------------------

    def _update_state(self) -> None:
        if self.paused:
            state = PAUSED
        elif not self.model_ready:
            state = LOADING
        elif self.source.error:
            state = MIC_ERROR
        elif self.segmenter.speaking:
            state = SPEAKING
        else:
            state = LISTENING
        if state != self._state:
            self._state = state
            self.on_state(state)

    def _emit(self, audio) -> None:
        started = datetime.now() - timedelta(seconds=len(audio) / SAMPLE_RATE)
        self._queue.put((audio, started))

    def _listen(self) -> None:
        try:
            for frame in self.source.frames():
                if self._reset_needed or self.paused:
                    # Half an utterance from before a pause must not be glued
                    # to what is said after it.
                    self._reset_needed = False
                    self.segmenter.reset()
                    self.vad.reset()
                    if self.paused:
                        continue
                audio = self.segmenter.feed(frame, self.vad(frame))
                if audio is not None:
                    self._emit(audio)
                self._update_state()
            audio = self.segmenter.flush()
            if audio is not None:
                self._emit(audio)
        except Exception:
            log.exception("listen thread crashed")
        finally:
            self._queue.put(None)

    def _transcribe(self) -> None:
        self._update_state()
        try:
            self.transcriber.load()
            self.model_ready = True
        except Exception as e:
            log.exception("cannot load model")
            self.model_error = str(e)
        self._update_state()
        while True:
            item = self._queue.get()
            if item is None:
                return
            if not self.model_ready:
                continue
            audio, started = item
            try:
                text = self.transcriber.transcribe(audio)
                if text:
                    text = apply_wake_word(text, self.cfg.wake_word)
                if not text:
                    continue
                note = self.store.append(text, started)
                if self.cfg.save_audio:
                    self.store.save_audio(audio, started)
                self.on_note(note)
            except Exception:
                log.exception("transcription failed")
