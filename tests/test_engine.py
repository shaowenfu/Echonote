"""The pipeline with a scripted VAD and transcriber (no models needed)."""

import numpy as np

from echonote import FRAME_SAMPLES, engine
from echonote.config import Config
from echonote.engine import Engine
from echonote.notes import NoteStore


class FakeSource:
    error = None

    def __init__(self, probs):
        self.probs = probs

    def set_paused(self, paused):
        pass

    def stop(self):
        pass

    def frames(self):
        for p in self.probs:
            yield np.full(FRAME_SAMPLES, p, dtype=np.float32)


class FakeVAD:
    def reset(self):
        pass

    def __call__(self, frame):
        return float(frame[0])


class FakeTranscriber:
    device = "cpu"

    def __init__(self, texts):
        self.texts = iter(texts)
        self.lengths = []

    def load(self):
        pass

    def transcribe(self, audio):
        self.lengths.append(len(audio))
        return next(self.texts)


def run(tmp_path, probs, texts, **cfg):
    notes, states = [], []
    transcriber = FakeTranscriber(texts)
    eng = Engine(
        Config(**cfg), FakeSource(probs), FakeVAD(), transcriber, NoteStore(tmp_path),
        on_note=notes.append, on_state=states.append,
    )
    eng.start()
    eng.join()
    return notes, states, transcriber


SPEECH, GAP = [0.9] * 30, [0.0] * 40


def test_each_utterance_becomes_a_note(tmp_path):
    notes, states, _ = run(tmp_path, GAP + SPEECH + GAP + SPEECH + GAP, ["第一句", "第二句"])
    assert [n.text for n in notes] == ["第一句", "第二句"]
    lines = NoteStore(tmp_path).today_lines()
    assert [line.split(" ", 2)[2] for line in lines] == ["第一句", "第二句"]
    assert states[0] == engine.LOADING and engine.LISTENING in states


def test_rejected_transcription_writes_nothing(tmp_path):
    notes, _, transcriber = run(tmp_path, GAP + SPEECH + GAP, [None])
    assert notes == [] and len(transcriber.lengths) == 1
    assert not list(tmp_path.iterdir())


def test_speech_still_open_at_end_of_stream_is_kept(tmp_path):
    notes, _, _ = run(tmp_path, GAP + SPEECH, ["没说完"])
    assert [n.text for n in notes] == ["没说完"]


def test_wake_word_filters_notes(tmp_path):
    notes, _, _ = run(
        tmp_path, GAP + SPEECH + GAP + SPEECH + GAP, ["随便聊聊", "记一下，买牛奶"], wake_word="记一下"
    )
    assert [n.text for n in notes] == ["买牛奶"]


def test_save_audio(tmp_path):
    run(tmp_path, GAP + SPEECH + GAP, ["有录音"], save_audio=True)
    assert len(list((tmp_path / "audio").glob("*.wav"))) == 1
