from datetime import datetime

import numpy as np

from echonote.notes import NoteStore


def test_append_creates_daily_file(tmp_path):
    store = NoteStore(tmp_path / "notes")
    store.append("第一条", datetime(2026, 12, 12, 9, 5, 3))
    store.append("第二条\n有换行", datetime(2026, 12, 12, 23, 59, 59))
    store.append("第二天", datetime(2026, 12, 13, 0, 0, 1))
    first = (tmp_path / "notes" / "2026-12-12.md").read_text(encoding="utf-8")
    assert first == "# 2026-12-12\n\n- 09:05:03 第一条\n- 23:59:59 第二条 有换行\n"
    assert (tmp_path / "notes" / "2026-12-13.md").exists()


def test_today_lines(tmp_path):
    store = NoteStore(tmp_path)
    assert store.today_lines() == []
    note = store.append("hello")
    assert store.today_lines() == [note.line()]


def test_save_audio(tmp_path):
    store = NoteStore(tmp_path)
    path = store.save_audio(np.zeros(1600, np.float32), datetime(2026, 1, 2, 3, 4, 5))
    assert path.name == "2026-01-02_03-04-05.wav"
    assert path.stat().st_size == 44 + 3200
