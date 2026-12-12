"""Real models on a real recording. Needs ECHONOTE_TEST_WAV (16 kHz mono wav)
and, optionally, ECHONOTE_TEST_EXPECT (a word that must appear in the notes)."""

import os

import pytest

wav = os.environ.get("ECHONOTE_TEST_WAV")
pytestmark = pytest.mark.skipif(not wav, reason="ECHONOTE_TEST_WAV not set")


def test_wav_to_notes(tmp_path):
    from echonote.audio import WavFileSource
    from echonote.config import Config
    from echonote.engine import Engine
    from echonote.notes import NoteStore
    from echonote.transcriber import Transcriber
    from echonote.vad import SileroVAD

    language = os.environ.get("ECHONOTE_TEST_LANG", "zh")
    cfg = Config(model="tiny", language=language)
    if language != "zh":
        cfg.initial_prompt = ""
    store = NoteStore(tmp_path)
    eng = Engine(cfg, WavFileSource(wav), SileroVAD(), Transcriber(cfg), store)
    eng.start()
    eng.join()
    assert eng.model_error is None
    text = " ".join(store.today_lines()).lower()
    assert text
    expect = os.environ.get("ECHONOTE_TEST_EXPECT")
    if expect:
        assert expect.lower() in text
