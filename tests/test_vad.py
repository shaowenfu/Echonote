import numpy as np

from echonote import FRAME_SAMPLES
from echonote.vad import SileroVAD


def test_silence_and_noise_are_not_speech():
    vad = SileroVAD()
    rng = np.random.default_rng(0)
    quiet = [vad(np.zeros(FRAME_SAMPLES, np.float32)) for _ in range(30)]
    vad.reset()
    noise = [vad((rng.standard_normal(FRAME_SAMPLES) * 0.05).astype(np.float32)) for _ in range(30)]
    assert max(quiet) < 0.3
    assert max(noise) < 0.5
