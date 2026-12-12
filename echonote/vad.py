"""Silero VAD through onnxruntime (no PyTorch needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import FRAME_SAMPLES, SAMPLE_RATE

MODEL_PATH = Path(__file__).parent / "assets" / "silero_vad.onnx"
CONTEXT = 64  # samples of the previous frame the model expects in front


class SileroVAD:
    def __init__(self, model_path: Path = MODEL_PATH):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        """Speech probability for one 512-sample float32 frame."""
        if frame.shape != (FRAME_SAMPLES,):
            raise ValueError(f"expected {FRAME_SAMPLES} samples, got {frame.shape}")
        x = np.concatenate([self._context, frame]).astype(np.float32)[None, :]
        out, self._state = self._session.run(
            None, {"input": x, "state": self._state, "sr": self._sr}
        )
        self._context = x[0, -CONTEXT:]
        return float(out[0, 0])
