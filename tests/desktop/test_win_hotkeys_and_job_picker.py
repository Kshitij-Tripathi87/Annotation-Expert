"""Tests for ported RegisterHotKey, SelectionBinder, pick_job, and overlay alignment guard."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QRect
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from cvat_harness.agent.ui import Overlay
from cvat_harness.desktop import win_hotkeys
from cvat_harness.desktop.job_picker import (
    PickableJob,
    SelectionBinder,
    StaleSelectionError,
    pick_job,
)

JOBS = [
    PickableJob(job_id=101, task_id=7, project_id="proj-a", label="Line 3 inspection", start_frame=0, stop_frame=9),
    PickableJob(job_id=102, task_id=8, project_id="proj-a", label="Line 4 inspection", users=("alice",)),
]


def test_pick_job_by_id_ordinal_number_and_label():
    assert pick_job("job 101", JOBS).job_id == 101
    assert pick_job("the second one", JOBS).job_id == 102
    assert pick_job("2", JOBS).job_id == 102
    assert pick_job("line 3", JOBS).job_id == 101
    assert pick_job("job 999", JOBS) is None
    assert pick_job("inspection", JOBS) is None  # ambiguous


def test_selection_binder_permissions_bounds_and_invalidation():
    binder = SelectionBinder(JOBS)
    assert [j.job_id for j in binder.visible("bob")] == [101]
    with pytest.raises(PermissionError):
        binder.select("bob", 102)

    assert binder.select("alice", 101, start_frame=5).start_frame == 5
    with pytest.raises(ValueError):
        binder.select("alice", 101, start_frame=10)

    old = binder.select("alice", 101)
    assert binder.check("alice", old.token).job.job_id == 101
    new = binder.select("alice", 102)
    with pytest.raises(StaleSelectionError):
        binder.check("alice", old.token)
    assert binder.check("alice", new.token).job.job_id == 102

    binder.clear("alice")
    with pytest.raises(StaleSelectionError):
        binder.check("alice", new.token)


def test_win_hotkeys_constants_and_non_windows_noop(monkeypatch):
    assert (win_hotkeys.VK_J, win_hotkeys.VK_K) == (0x4A, 0x4B)
    monkeypatch.setattr(win_hotkeys.sys, "platform", "linux")
    assert win_hotkeys.start_windows_hotkeys(lambda: None) is None


def test_overlay_hides_boxes_when_alignment_unknown():
    _ = QApplication.instance() or QApplication([])
    ov = Overlay(QRect(0, 0, 320, 240))
    ov.set_canvas(QRect(10, 10, 300, 220))
    ov.set_image_size(300, 220)
    ov.show_frame(0, [{"label": "crate", "box": [20, 20, 120, 120], "decision": "accept"}], 1, 10)

    ov.set_aligned(False)
    img_hidden = QImage(320, 240, QImage.Format.Format_ARGB32)
    img_hidden.fill(0)
    ov.render(img_hidden)
    assert img_hidden.constBits().tobytes() == bytes(320 * 240 * 4)

    ov.set_aligned(True)
    img_shown = QImage(320, 240, QImage.Format.Format_ARGB32)
    img_shown.fill(0)
    ov.render(img_shown)
    assert img_shown.constBits().tobytes() != bytes(320 * 240 * 4)
