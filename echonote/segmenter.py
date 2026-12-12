"""Turns a stream of (frame, speech probability) into whole utterances."""

from __future__ import annotations

from collections import deque

import numpy as np

from . import FRAME_SAMPLES, SAMPLE_RATE

FRAME_MS = FRAME_SAMPLES * 1000 / SAMPLE_RATE
# Silence kept after the last word so it is not clipped.
TAIL_MS = 200


class Segmenter:
    def __init__(
        self,
        threshold: float = 0.5,
        silence_ms: int = 800,
        min_speech_ms: int = 400,
        pre_roll_ms: int = 500,
        max_segment_s: float = 30,
    ):
        self.threshold = threshold
        # Hysteresis: once speaking, a lower probability still counts as speech.
        self.release = max(threshold - 0.15, 0.05)
        self.silence_frames = max(1, round(silence_ms / FRAME_MS))
        self.min_speech_frames = max(1, round(min_speech_ms / FRAME_MS))
        self.max_frames = max(1, round(max_segment_s * 1000 / FRAME_MS))
        self.tail_frames = round(TAIL_MS / FRAME_MS)
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(1, round(pre_roll_ms / FRAME_MS)))
        self._frames: list[np.ndarray] = []
        self._speech = 0
        self._silence = 0
        self.speaking = False

    def reset(self) -> None:
        self._pre_roll.clear()
        self._frames = []
        self._speech = self._silence = 0
        self.speaking = False

    def feed(self, frame: np.ndarray, prob: float) -> np.ndarray | None:
        """Add one frame. Returns a finished utterance, or None."""
        if not self.speaking:
            if prob < self.threshold:
                self._pre_roll.append(frame)
                return None
            self.speaking = True
            self._frames = [*self._pre_roll, frame]
            self._pre_roll.clear()
            self._speech, self._silence = 1, 0
            return None

        self._frames.append(frame)
        if prob >= self.release:
            self._speech += 1
            self._silence = 0
        else:
            self._silence += 1

        if self._silence >= self.silence_frames:
            return self._finish(trim=self._silence - self.tail_frames)
        if len(self._frames) >= self.max_frames:
            return self._finish(trim=0)
        return None

    def flush(self) -> np.ndarray | None:
        """End the current utterance now (stream closed or paused)."""
        if not self.speaking:
            return None
        return self._finish(trim=max(0, self._silence - self.tail_frames))

    def _finish(self, trim: int) -> np.ndarray | None:
        frames, speech = self._frames, self._speech
        self.reset()
        if speech < self.min_speech_frames:
            return None
        if trim > 0:
            frames = frames[:-trim]
        return np.concatenate(frames)
