"""Speech to text with faster-whisper, plus filtering of made-up output."""

from __future__ import annotations

import logging
import re

import numpy as np

from .config import Config

log = logging.getLogger(__name__)

# Whisper invents these on noise or silence (they come from video subtitles).
HALLUCINATION_PARTS = (
    "谢谢观看",
    "感谢观看",
    "谢谢收看",
    "感谢收看",
    "点赞",
    "订阅",
    "字幕由",
    "字幕提供",
    "字幕志愿者",
    "amara.org",
    "明镜与点点",
    "thanks for watching",
    "thank you for watching",
    "subtitles by",
    "ご視聴ありがとう",
)
HALLUCINATION_EXACT = {"you", "thank you", "bye", "谢谢大家", "谢谢", "嗯", "啊", "字幕"}

_PUNCT = re.compile(r"[\s\.,!?;:，。！？；：、…~\-\"'“”‘’()（）]+")


def _bare(text: str) -> str:
    return _PUNCT.sub("", text).lower()


def is_hallucination(text: str, prompt: str = "") -> bool:
    lowered = text.lower()
    if any(part in lowered for part in HALLUCINATION_PARTS):
        return True
    bare = _bare(text)
    if not bare or bare in {_bare(x) for x in HALLUCINATION_EXACT}:
        return True
    # The model sometimes just repeats the prompt back.
    return bool(prompt) and bare == _bare(prompt)


def apply_wake_word(text: str, wake_word: str) -> str | None:
    """With a wake word set, keep only sentences that start with it."""
    if not wake_word:
        return text
    stripped = text.lstrip()
    if not stripped.lower().startswith(wake_word.lower()):
        return None
    rest = _PUNCT.match(stripped[len(wake_word) :])
    rest_text = stripped[len(wake_word) + (rest.end() if rest else 0) :]
    return rest_text or None


class Transcriber:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._model = None
        self.device = ""

    def load(self) -> None:
        """Load the model (downloads it on first run)."""
        from faster_whisper import WhisperModel as _WhisperModel

        def WhisperModel(name, **kwargs):
            # Use the copy already on disk without touching the network;
            # only go online when the model has never been downloaded.
            try:
                return _WhisperModel(name, local_files_only=True, **kwargs)
            except Exception:
                log.info("model %s not on disk yet, downloading", name)
                return _WhisperModel(name, **kwargs)

        device = self.cfg.device
        if device == "auto":
            import ctranslate2

            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        if device == "cuda":
            try:
                self._model = WhisperModel(self.cfg.model, device="cuda", compute_type="float16")
                # Missing CUDA libraries only show up when the model first runs.
                list(self._model.transcribe(np.zeros(16000, np.float32), language="en")[0])
                self.device = "cuda"
                return
            except Exception as e:
                log.warning("GPU unavailable (%s), using CPU", e)
        self._model = WhisperModel(self.cfg.model, device="cpu", compute_type="int8")
        self.device = "cpu"

    def transcribe(self, audio: np.ndarray) -> str | None:
        """Text of one utterance, or None if there is nothing believable in it."""
        if self._model is None:
            self.load()
        language = None if self.cfg.language == "auto" else self.cfg.language
        prompt = self.cfg.initial_prompt or None
        segments, _info = self._model.transcribe(
            audio,
            language=language,
            beam_size=5,
            initial_prompt=prompt,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        parts = []
        for seg in segments:
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -0.7:
                continue
            if seg.avg_logprob < -1.0 or seg.compression_ratio > 2.4:
                continue
            parts.append(seg.text.strip())
        text = " ".join(p for p in parts if p).strip()
        if not text or is_hallucination(text, prompt or ""):
            return None
        return text
