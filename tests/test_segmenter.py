import numpy as np

from echonote import FRAME_SAMPLES
from echonote.segmenter import FRAME_MS, Segmenter


def run(seg, probs):
    """Feed one frame per probability; each frame is filled with its index."""
    out = []
    for i, p in enumerate(probs):
        audio = seg.feed(np.full(FRAME_SAMPLES, i, dtype=np.float32), p)
        if audio is not None:
            out.append(audio)
    return out


def frames(ms):
    return round(ms / FRAME_MS)


def test_silence_produces_nothing():
    assert run(Segmenter(), [0.0] * 200) == []


def test_one_utterance_with_pre_roll_and_trimmed_tail():
    seg = Segmenter(silence_ms=800, pre_roll_ms=500, min_speech_ms=400)
    probs = [0.0] * 50 + [0.9] * 40 + [0.0] * 40
    (audio,) = run(seg, probs)
    indices = audio[::FRAME_SAMPLES]
    # Starts 500 ms before the first speech frame (index 50)...
    assert indices[0] == 50 - frames(500)
    # ...and keeps 200 ms after the last one (index 89).
    assert indices[-1] == 89 + frames(200)
    assert not seg.speaking


def test_short_pause_does_not_split():
    seg = Segmenter(silence_ms=800)
    probs = [0.9] * 30 + [0.0] * frames(500) + [0.9] * 30 + [0.0] * 40
    assert len(run(seg, probs)) == 1


def test_long_pause_splits():
    seg = Segmenter(silence_ms=800)
    probs = [0.9] * 30 + [0.0] * frames(1000) + [0.9] * 30 + [0.0] * 40
    assert len(run(seg, probs)) == 2


def test_short_noise_is_dropped():
    seg = Segmenter(min_speech_ms=400)
    assert run(seg, [0.0] * 20 + [0.9] * 5 + [0.0] * 60) == []


def test_long_speech_is_cut_at_max_length():
    seg = Segmenter(max_segment_s=2)
    out = run(seg, [0.9] * frames(5000))
    assert len(out) == 2
    assert all(len(a) == frames(2000) * FRAME_SAMPLES for a in out)


def test_hysteresis_keeps_weak_speech():
    seg = Segmenter(threshold=0.5, silence_ms=300)
    # 0.4 is below the start threshold but above the release threshold.
    probs = [0.9] * 5 + [0.4] * 40 + [0.0] * 20
    (audio,) = run(seg, probs)
    assert len(audio) // FRAME_SAMPLES >= 45


def test_flush_returns_open_utterance():
    seg = Segmenter()
    assert run(seg, [0.9] * 30) == []
    assert seg.flush() is not None
    assert seg.flush() is None
