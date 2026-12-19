import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
pytest.importorskip("PySide6")
from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication

from cvat_harness.agent.app import build_session
from cvat_harness.agent.permissions import Mode
from cvat_harness.agent.ui import CanvasPicker, Controller, Hud, Overlay
from cvat_harness.config import load_config

import conftest


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def painted(widget) -> int:
    img = widget.grab().toImage()
    return sum(1 for x in range(0, img.width(), 3) for y in range(0, img.height(), 3)
               if img.pixelColor(x, y).alpha() > 0)


def test_hud_mode_choice_and_approval_flow(app):
    hud = Hud("top-right")
    got = []
    hud.mode_chosen.connect(lambda t, m, r: got.append((t, m, r)))
    hud.input.setText("annotate all frames"); hud._send()
    hud.ask_mode("annotate all frames")
    assert not hud.mode_box.isHidden()
    hud.btn_auto.click()
    assert got == [("annotate all frames", "autonomous", False)] and hud.mode_box.isHidden()
    answers = []
    hud.answered.connect(answers.append)
    hud.show_ask("Annotate task 1, frames 0 to 11"); assert not hud.ask_box.isHidden()
    hud.ask_box.findChildren(type(hud.btn_watch))[0].click()              # Approve
    assert answers == [True] and hud.ask_box.isHidden()


def test_hud_chunk_approve_reject_and_stop(app):
    hud = Hud("top-right")
    info = {"range": [0, 299], "frames": 300, "decisions": {"accept": 250, "review": 12},
            "tracks": [{"track_id": "abcd1234", "label": "crate", "frames": 300,
                        "review": 2, "mean_confidence": 0.91}]}
    answers = []
    hud.chunk_answered.connect(answers.append)
    hud.show_chunk_ask(info)
    assert not hud.ask_box.isHidden() and not hud.btn_chunk_stop.isHidden()
    assert "0–299" in hud.ask_label.text() and "crate #abcd" in hud.ask_label.text()
    hud.btn_yes.click()
    hud.show_chunk_ask(info); hud.btn_no.click()
    hud.show_chunk_ask(info); hud.btn_chunk_stop.click()
    assert answers == ["approve", "reject", "stop"]
    assert hud.ask_box.isHidden()


def test_overlay_is_click_through_and_draws_boxes(app):
    from PySide6.QtCore import Qt
    ov = Overlay(QRect(0, 0, 640, 480))
    assert ov.windowFlags() & Qt.WindowType.WindowTransparentForInput
    ov.set_canvas(QRect(100, 80, 400, 300)); ov.set_image_size(150, 150)
    ov.show()
    assert painted(ov) == 0                                                # nothing drawn until the agent works
    ov.show_frame(3, [{"label": "ball", "box": [10, 10, 40, 40], "decision": "accept", "track": "abcd1234", "confidence": 0.93},
                      {"label": "crate", "box": [60, 60, 100, 90], "decision": "review", "track": None, "confidence": None}], 4, 12)
    assert painted(ov) > 200
    ov.clear(); assert painted(ov) == 0


def test_canvas_picker_returns_virtual_desktop_coordinates(app):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    picker = CanvasPicker()
    picker.setGeometry(QRect(-800, 0, 1200, 800))
    selected, canceled = [], []
    picker.selected.connect(selected.append)
    picker.canceled.connect(lambda: canceled.append(True))
    picker.show_picker()
    QTest.mousePress(picker, Qt.MouseButton.LeftButton, pos=QPoint(100, 120))
    QTest.mouseMove(picker, QPoint(500, 420))
    QTest.mouseRelease(picker, Qt.MouseButton.LeftButton, pos=QPoint(500, 420))
    # QRect includes both endpoints, so a drag from (100,120) to (500,420)
    # spans 401 by 301 pixels.
    assert selected == [QRect(-700, 120, 401, 301)]
    assert not canceled


def test_controller_drives_widgets_from_events(app, tmp_path):
    cfg = load_config(conftest.CFG)
    sess, adapter = build_session(cfg, {"audit_log": str(tmp_path / "a.jsonl"), "demo_frames": 40}, demo=True)
    hud, ov = Hud(), Overlay(QRect(0, 0, 640, 480))
    ctl = Controller(sess, hud, ov, None, lambda t: (300, 300))
    sess.ask = lambda d: True                                              # bypass the interactive approval
    sess.ask_chunk = lambda info: "approve"
    sess.handle("annotate frames 0 to 5", Mode.SUPERVISED)
    app.processEvents()
    assert "Done:" in hud.status.text() and "draft" in hud.status.text()
    assert ov.progress[2] == 6 and ov.shapes
    assert "task 1" in hud.context.text()


def test_controller_chunk_dialog_roundtrip_from_worker(app, tmp_path):
    import pytest
    from PySide6.QtTest import QTest

    cfg = load_config(conftest.CFG)
    cfg.chunk_frames = 4
    sess, adapter = build_session(cfg, {"audit_log": str(tmp_path / "a.jsonl"), "demo_frames": 12}, demo=True)
    hud, ov = Hud(), Overlay(QRect(0, 0, 640, 480))
    ctl = Controller(sess, hud, ov, None, lambda t: (150, 150))
    sess.ask = lambda d: True                 # only the chunk dialog uses the real blocking Controller path
    ctl.run("annotate frames 0 to 3", "supervised", False)
    for _ in range(2000):
        app.processEvents()
        if not hud.ask_box.isHidden() and hud._ask_kind == "chunk":
            break
        QTest.qWait(10)
    else:
        pytest.fail("chunk approval dialog did not appear")
    assert "0–3" in hud.ask_label.text()
    hud.btn_yes.click()
    for _ in range(2000):
        app.processEvents()
        if hud.btn_stop.isHidden():            # Controller emitted idle after the worker finished
            break
        QTest.qWait(10)
    else:
        pytest.fail("worker did not finish after chunk approval")
    assert set(adapter.tasks[1]["predicted"]) == {0, 1, 2, 3}
    assert sess.last_run["decisions"]
