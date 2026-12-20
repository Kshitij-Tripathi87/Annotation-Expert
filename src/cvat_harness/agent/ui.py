"""Overlay and HUD (PySide6). Target: Windows. Verified here only by rendering offscreen.

Overlay  : full-screen, transparent, always on top, click-through. Draws what the agent sees and plans.
Hud      : small panel in a screen corner. Text box, mic, mode choice, approvals, stop.
"""
from __future__ import annotations

import threading
from typing import Callable, Optional

from PySide6.QtCore import QObject, QPoint, QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QApplication, QCheckBox, QHBoxLayout, QLabel, QLineEdit,
                               QProgressBar, QPushButton, QVBoxLayout, QWidget)

COLORS = {"accept": QColor(46, 204, 113), "review": QColor(241, 196, 15),
          "reject": QColor(231, 76, 60), "pending": QColor(120, 170, 255)}


class Overlay(QWidget):
    """The agent's transparent eyes. Never takes input, so CVAT stays fully usable underneath."""

    def __init__(self, screen_rect: Optional[QRect] = None):
        super().__init__()
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint |
                            Qt.WindowType.Tool | Qt.WindowType.WindowTransparentForInput)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        if screen_rect is None:
            # Cover the complete virtual desktop.  Using only the primary
            # screen leaves the overlay clipped when CVAT is on a secondary
            # monitor, which is a common Windows workstation setup.
            screens = QApplication.screens()
            screen_rect = screens[0].geometry()
            for screen in screens[1:]:
                screen_rect = screen_rect.united(screen.geometry())
        self.setGeometry(screen_rect)
        self.canvas = QRect(int(screen_rect.width() * 0.2), int(screen_rect.height() * 0.15),
                            int(screen_rect.width() * 0.6), int(screen_rect.height() * 0.7))
        self.image_size = (1, 1)
        self.shapes: list[dict] = []
        self.progress: Optional[tuple[int, int, int]] = None      # frame, done, total
        self.active = False
        self.note = ""
        self.aligned = True  # set False when alignment is unknown to avoid drawing wrong boxes

    def set_aligned(self, aligned: bool) -> None:
        """Hide overlay boxes whenever alignment is unknown or uncertain."""
        self.aligned = bool(aligned)
        self.update()

    # -- state
    def set_canvas(self, rect: QRect) -> None:
        # agent.yaml stores screen coordinates. QWidget painting uses the
        # overlay's local coordinates, so account for a virtual desktop whose
        # origin is not (0, 0) (for example a monitor to the left of primary).
        self.canvas = rect.translated(-self.geometry().topLeft())
        self.update()

    def set_image_size(self, w: int, h: int) -> None:
        self.image_size = (max(1, w), max(1, h))

    def show_frame(self, frame: int, shapes: list[dict], done: int, total: int) -> None:
        self.shapes, self.progress, self.active = shapes, (frame, done, total), True
        self.update()

    def finish(self, note: str = "") -> None:
        self.active, self.note = False, note
        self.update()

    def clear(self) -> None:
        self.shapes, self.progress, self.active, self.note = [], None, False, ""
        self.update()

    # -- mapping assumes CVAT's canvas is fitted to its window (calibrated rectangle)
    def _map(self, box) -> QRectF:
        iw, ih = self.image_size
        c = self.canvas
        s = min(c.width() / iw, c.height() / ih)
        ox = c.x() + (c.width() - iw * s) / 2
        oy = c.y() + (c.height() - ih * s) / 2
        x1, y1, x2, y2 = box
        return QRectF(ox + x1 * s, oy + y1 * s, (x2 - x1) * s, (y2 - y1) * s)

    def paintEvent(self, _):
        if not self.aligned:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.active or self.shapes:
            self._brackets(p, self.canvas, QColor(120, 220, 255, 200 if self.active else 90))
        f = QFont(); f.setPointSize(9); f.setBold(True); p.setFont(f)
        for sh in self.shapes:
            col = COLORS.get(sh.get("decision", "pending"), COLORS["pending"])
            fill = QColor(col); fill.setAlpha(48)
            r = None
            mask_rle = sh.get("mask")
            if isinstance(mask_rle, dict) and mask_rle.get("encoding") == "row-major-background-first-v1":
                from ..geometry import decode_mask_rle
                import numpy as np

                bitmap = decode_mask_rle(mask_rle)
                mh, mw = bitmap.shape
                rgba = np.zeros((mh, mw, 4), dtype=np.uint8)
                rgba[bitmap] = (col.red(), col.green(), col.blue(), 88)
                qimg = QImage(rgba.data, mw, mh, mw * 4, QImage.Format.Format_RGBA8888).copy()
                dst = self._map((0, 0, self.image_size[0], self.image_size[1]))
                p.drawImage(dst, qimg)
            poly_pts = sh.get("polygon")
            if poly_pts and len(poly_pts) >= 3:
                mapped_pts = []
                for pt in poly_pts:
                    px, py = float(pt[0]), float(pt[1])
                    tl = self._map((px, py, px + 1, py + 1)).topLeft()
                    mapped_pts.append(tl)
                p.setPen(QPen(col, 2)); p.setBrush(fill)
                p.drawPolygon(QPolygonF(mapped_pts))
            if sh.get("box"):
                r = self._map(sh["box"])
                p.setPen(QPen(col, 2)); p.setBrush(QColor(col.red(), col.green(), col.blue(), 36) if not mask_rle and not poly_pts else Qt.BrushStyle.NoBrush)
                p.drawRect(r)
            if r is None:
                continue
            tag = f'{sh["label"]}' + (f' #{sh["track"][:4]}' if sh.get("track") else "") + \
                  (f' {sh["confidence"]:.2f}' if sh.get("confidence") is not None else "")
            tw = p.fontMetrics().horizontalAdvance(tag) + 8
            p.setBrush(col); p.setPen(Qt.PenStyle.NoPen)
            p.drawRect(QRectF(r.x(), r.y() - 16, tw, 16))
            p.setPen(QColor(20, 20, 20)); p.drawText(QPointF_(r.x() + 4, r.y() - 4), tag)
        if self.progress:
            frame, done, total = self.progress
            c = self.canvas
            bar = QRectF(c.x(), c.bottom() + 8, c.width(), 6)
            p.setPen(Qt.PenStyle.NoPen); p.setBrush(QColor(255, 255, 255, 60)); p.drawRect(bar)
            p.setBrush(QColor(120, 220, 255, 220)); p.drawRect(QRectF(bar.x(), bar.y(), bar.width() * done / max(1, total), 6))
            p.setPen(QColor(235, 245, 255)); p.drawText(QPointF_(c.x(), c.bottom() + 28),
                                                         f"frame {frame}   {done}/{total}" + (f"   {self.note}" if self.note else ""))

    @staticmethod
    def _brackets(p, r: QRect, col: QColor, n: int = 22):
        p.setPen(QPen(col, 3)); p.setBrush(Qt.BrushStyle.NoBrush)
        for (x, y, dx, dy) in ((r.left(), r.top(), 1, 1), (r.right(), r.top(), -1, 1),
                               (r.left(), r.bottom(), 1, -1), (r.right(), r.bottom(), -1, -1)):
            p.drawLine(x, y, x + dx * n, y); p.drawLine(x, y, x, y + dy * n)


class CanvasPicker(QWidget):
    """Temporary full-desktop picker used to calibrate the CVAT canvas.

    The returned rectangle is in virtual-desktop screen coordinates, matching
    the ``canvas`` value accepted by :meth:`Overlay.set_canvas`.  It is a
    separate window because the normal overlay is intentionally click-through.
    """

    selected = Signal(QRect)
    canceled = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint |
                            Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        screens = QApplication.screens()
        rect = screens[0].geometry()
        for screen in screens[1:]:
            rect = rect.united(screen.geometry())
        self.setGeometry(rect)
        self._start = None
        self._current = None

    def show_picker(self):
        self.show(); self.raise_(); self.activateWindow()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._start = event.position().toPoint()
            self._current = self._start
            self.update()

    def mouseMoveEvent(self, event):
        if self._start is not None:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self._start is None:
            return
        end = event.position().toPoint()
        local = QRect(self._start, end).normalized()
        self._start = self._current = None
        self.hide()
        if local.width() < 20 or local.height() < 20:
            self.canceled.emit()
        else:
            self.selected.emit(local.translated(self.geometry().topLeft()))
        self.deleteLater()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.hide(); self.canceled.emit(); self.deleteLater()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(20, 30, 40, 70))
        p.setPen(QPen(QColor(120, 220, 255, 230), 2))
        p.drawText(20, 32, "Drag around the CVAT image canvas. Esc cancels.")
        if self._start is not None and self._current is not None:
            p.setBrush(QColor(120, 220, 255, 45))
            p.drawRect(QRect(self._start, self._current).normalized())


def QPointF_(x, y):
    from PySide6.QtCore import QPointF
    return QPointF(x, y)


STYLE = """
QLabel { color: #aebdca; font-size: 12px; } QLabel#dim { color: #95a9b9; font-size: 11px; }
QLabel#title { font-size: 12px; font-weight: 700; color: #ffffff; }
QLabel#badge { background: rgba(74, 168, 255, 32); color: #7cc0ff; border: 1px solid rgba(74, 168, 255, 110); border-radius: 6px; padding: 1px 5px; font-size: 10px; font-weight: 600; }
QLabel#preview { background: rgba(245, 166, 35, 42); color: #ffd080; border: 1px solid rgba(245, 166, 35, 140); border-radius: 6px; padding: 2px 6px; font-size: 10px; font-weight: 700; }
QLineEdit { background: #0b1520; color: #e8eef3; border: 1px solid #2c4a5f; border-radius: 9px; padding: 6px 9px; font-size: 12px; }
QPushButton { background: #1a2c3d; color: #e8eef3; border: 1px solid #2c4a5f; border-radius: 9px; padding: 5px 10px; font-size: 12px; }
QPushButton:hover { background: #22394e; }
QPushButton#go { background: #125c53; border-color: #2dd4bf; }
QPushButton#stop { background: #5a2430; border-color: #8a3a49; }
QPushButton#icon { padding: 4px 6px; font-size: 11px; }
QProgressBar { background: #0b1520; border: 1px solid #2c4a5f; border-radius: 5px; height: 8px; text-align: center; }
QProgressBar::chunk { background: #4aa8ff; border-radius: 4px; }
QCheckBox { color: #aebdca; }
"""


class Hud(QWidget):
    submitted = Signal(str)
    mode_chosen = Signal(str, str, bool)           # text, mode, remember
    stop_clicked = Signal()
    mic_clicked = Signal()
    mic_pressed = Signal()
    mic_released = Signal()
    ptt_pressed = Signal()
    ptt_released = Signal()
    calibrate_clicked = Signal()
    select_object_clicked = Signal()
    perceive_clicked = Signal()
    settings_clicked = Signal()
    undo_clicked = Signal()
    transcript_confirmed = Signal(str)
    answered = Signal(bool)
    chunk_answered = Signal(str)                     # approve | reject | stop
    position_changed = Signal(int, int, str)         # x, y, screen_name

    def __init__(self, corner: str = "center", width: int = 380, supervised_only: bool = False):
        super().__init__()
        self.setObjectName("hud")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(STYLE)
        self.setFixedWidth(width)
        self.corner = corner
        self.supervised_only = supervised_only
        self.compact = False
        self._drag_offset: Optional[QPoint] = None
        self._user_moved = False
        self._saved_pos: Optional[QPoint] = None
        self._pending_text = ""

        v = QVBoxLayout(self); v.setContentsMargins(14, 12, 14, 12); v.setSpacing(7)
        head = QHBoxLayout(); head.setSpacing(5)
        self.dot = QLabel("●"); self.dot.setStyleSheet("color:#44e0eb")
        t = QLabel("Annotation agent"); t.setObjectName("title")
        self.supervised_badge = QLabel("Supervised"); self.supervised_badge.setObjectName("badge")
        self.supervised_badge.setVisible(supervised_only)
        head.addWidget(self.dot); head.addWidget(t); head.addWidget(self.supervised_badge); head.addStretch()
        self.btn_cal = QPushButton("Calibrate"); self.btn_cal.setObjectName("icon"); self.btn_cal.clicked.connect(self.calibrate_clicked)
        self.btn_settings = QPushButton("⚙"); self.btn_settings.setObjectName("icon"); self.btn_settings.setFixedWidth(24)
        self.btn_settings.setToolTip("Settings"); self.btn_settings.clicked.connect(self.settings_clicked)
        self.btn_compact = QPushButton("–"); self.btn_compact.setObjectName("icon"); self.btn_compact.setFixedWidth(24)
        self.btn_compact.setToolTip("Collapse / expand"); self.btn_compact.clicked.connect(self.toggle_compact)
        self.btn_close = QPushButton("✕"); self.btn_close.setObjectName("icon"); self.btn_close.setFixedWidth(24); self.btn_close.clicked.connect(self.hide)
        head.addWidget(self.btn_cal); head.addWidget(self.btn_settings); head.addWidget(self.btn_compact); head.addWidget(self.btn_close)
        v.addLayout(head)

        self.preview_banner = QLabel("SIMULATED PREVIEW — NOT A LIVE CVAT RUN")
        self.preview_banner.setObjectName("preview"); self.preview_banner.hide()
        v.addWidget(self.preview_banner)

        # Collapsible body (collapsed to compact header + status when idle if toggled)
        self.body = QWidget(); bv = QVBoxLayout(self.body); bv.setContentsMargins(0, 0, 0, 0); bv.setSpacing(6)
        self.context = QLabel("screen: unknown"); self.context.setObjectName("dim"); self.context.setWordWrap(True)
        self.status = QLabel("Ready. Select an object and describe the task."); self.status.setWordWrap(True)
        bv.addWidget(self.context); bv.addWidget(self.status)

        row = QHBoxLayout(); row.setSpacing(5)
        self.input = QLineEdit(); self.input.setPlaceholderText("Track this part through the remaining frames.")
        self.input.returnPressed.connect(self._send)
        self.btn_mic = QPushButton("Hold"); self.btn_mic.setFixedWidth(52)
        self.btn_mic.setToolTip("Hold to speak (local or hosted speech transcription)")
        self.btn_mic.clicked.connect(self.mic_clicked)
        self.btn_mic.pressed.connect(self.ptt_pressed)
        self.btn_mic.released.connect(self.ptt_released)
        self.btn_mic.pressed.connect(self.mic_pressed)
        self.btn_mic.released.connect(self.mic_released)
        row.addWidget(self.input); row.addWidget(self.btn_mic)
        bv.addLayout(row)

        # Live audio level meter (shown while PTT is held)
        self.level_bar = QProgressBar(); self.level_bar.setRange(0, 100); self.level_bar.setValue(0)
        self.level_bar.setTextVisible(False); self.level_bar.hide()
        bv.addWidget(self.level_bar)

        actions_row = QHBoxLayout(); actions_row.setSpacing(5)
        self.btn_perceive = QPushButton("Perceive")
        self.btn_perceive.setToolTip("Inspect open CVAT browser window, schema, modality, and online models")
        self.btn_perceive.clicked.connect(self.perceive_clicked)
        self.btn_select = QPushButton("Select object")
        self.btn_select.clicked.connect(self.select_object_clicked)
        actions_row.addWidget(self.btn_perceive); actions_row.addWidget(self.btn_select); actions_row.addStretch()
        bv.addLayout(actions_row)

        # mode choice
        self.mode_box = QWidget(); m = QVBoxLayout(self.mode_box); m.setContentsMargins(0, 0, 0, 0)
        m.addWidget(QLabel("How should I do this?"))
        self.btn_watch = QPushButton("I'll watch: ask me before each step"); self.btn_watch.setObjectName("go")
        self.btn_auto = QPushButton("Go autonomous: approve once, I run it within limits")
        self.remember = QCheckBox("Remember for this session")
        self.btn_watch.clicked.connect(lambda: self._choose("supervised"))
        self.btn_auto.clicked.connect(lambda: self._choose("autonomous"))
        if self.supervised_only:
            self.btn_auto.setEnabled(False)
            self.btn_auto.setToolTip("Disabled in supervised enterprise trial milestone")
            self.btn_auto.hide()
        m.addWidget(self.btn_watch); m.addWidget(self.btn_auto); m.addWidget(self.remember)
        bv.addWidget(self.mode_box); self.mode_box.hide()

        # transcript review box (voice commands must be confirmed before execution)
        self.transcript_box = QWidget(); tr = QVBoxLayout(self.transcript_box); tr.setContentsMargins(0, 0, 0, 0); tr.setSpacing(5)
        self.transcript_label = QLabel("Review English transcript before running:"); self.transcript_label.setObjectName("dim")
        self.transcript_edit = QLineEdit()
        self.btn_confirm_transcript = QPushButton("Confirm transcript"); self.btn_confirm_transcript.setObjectName("go")
        self.btn_confirm_transcript.clicked.connect(self._confirm_transcript)
        tr.addWidget(self.transcript_label); tr.addWidget(self.transcript_edit); tr.addWidget(self.btn_confirm_transcript)
        bv.addWidget(self.transcript_box); self.transcript_box.hide()

        # progress bar + metrics line
        self.progress_bar = QProgressBar(); self.progress_bar.setRange(0, 100); self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False); self.progress_bar.hide()
        self.metrics_label = QLabel(""); self.metrics_label.setObjectName("dim"); self.metrics_label.hide()
        bv.addWidget(self.progress_bar); bv.addWidget(self.metrics_label)

        # approval
        self.ask_box = QWidget(); a = QVBoxLayout(self.ask_box); a.setContentsMargins(0, 0, 0, 0); a.setSpacing(5)
        self.ask_label = QLabel(""); self.ask_label.setWordWrap(True)
        r2 = QHBoxLayout()
        self.btn_yes = QPushButton("Approve"); self.btn_yes.setObjectName("go")
        self.btn_no = QPushButton("Decline")
        self.btn_chunk_stop = QPushButton("Stop run"); self.btn_chunk_stop.setObjectName("stop")
        self.btn_yes.clicked.connect(lambda: self._answer(True))
        self.btn_no.clicked.connect(lambda: self._answer(False))
        self.btn_chunk_stop.clicked.connect(self._stop_chunk)
        r2.addWidget(self.btn_yes); r2.addWidget(self.btn_no); r2.addWidget(self.btn_chunk_stop)
        a.addWidget(self.ask_label); a.addLayout(r2)
        bv.addWidget(self.ask_box); self.ask_box.hide()
        self._ask_kind = "tool"
        self.plan = QLabel(""); self.plan.setObjectName("dim"); self.plan.setWordWrap(True); bv.addWidget(self.plan)
        self.btn_stop = QPushButton("■  Stop now"); self.btn_stop.setObjectName("stop")
        self.btn_stop.clicked.connect(self.stop_clicked); bv.addWidget(self.btn_stop); self.btn_stop.hide()
        self.btn_undo = QPushButton("Undo verified run")
        self.btn_undo.clicked.connect(self.undo_clicked); bv.addWidget(self.btn_undo); self.btn_undo.hide()
        v.addWidget(self.body)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        # Compact dark-navy capsule matching the approved reference HUD.
        p.setBrush(QColor(16, 28, 41, 244))
        p.setPen(QPen(QColor(44, 90, 115, 220), 1.5))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 16, 16)

    # -- placement (center default; preserves user-dragged position across updates)
    def set_saved_position(self, x: int | None, y: int | None) -> None:
        if x is not None and y is not None:
            self._saved_pos = QPoint(int(x), int(y))
            self._user_moved = True
        else:
            self._saved_pos = None
            self._user_moved = False

    def reset_to_center(self, screen_rect: Optional[QRect] = None) -> None:
        self.corner = "center"
        self._user_moved = False
        self._saved_pos = None
        self.place(screen_rect)

    def _clamp_to_virtual_desktop(self, pt: QPoint) -> QPoint:
        screens = QApplication.screens()
        if not screens:
            return pt
        bounds = screens[0].availableGeometry()
        for scr in screens[1:]:
            bounds = bounds.united(scr.availableGeometry())
        cx = max(bounds.left(), min(pt.x(), max(bounds.left(), bounds.right() - self.width())))
        cy = max(bounds.top(), min(pt.y(), max(bounds.top(), bounds.bottom() - self.height())))
        return QPoint(cx, cy)

    def place(self, screen_rect: Optional[QRect] = None) -> None:
        self.adjustSize()
        if self._user_moved and self._saved_pos is not None:
            self.move(self._clamp_to_virtual_desktop(self._saved_pos))
            return
        r = screen_rect or (QApplication.primaryScreen().availableGeometry() if QApplication.primaryScreen() else QRect(0, 0, 1280, 720))
        if self.corner == "center":
            x = r.center().x() - self.width() // 2
            y = r.center().y() - self.height() // 2
        elif self.corner == "top-center":
            x = r.center().x() - self.width() // 2
            y = r.top() + 20
        else:
            x = r.right() - self.width() - 16 if "right" in self.corner else r.left() + 16
            y = r.top() + 16 if "top" in self.corner else r.bottom() - self.height() - 16
        self.move(self._clamp_to_virtual_desktop(QPoint(x, y)))

    def summon(self) -> None:
        self.show(); self.place(); self.raise_(); self.activateWindow(); self.input.setFocus()

    # -- flow
    def _send(self):
        text = self.input.text().strip()
        if not text:
            return
        self._pending_text = text
        self.input.clear()
        self.submitted.emit(text)

    def ask_mode(self, text: str):
        self._pending_text = text
        self.status.setText(f"“{text}”")
        self.mode_box.show(); self.place()

    def _choose(self, mode: str):
        self.mode_box.hide()
        self.mode_chosen.emit(self._pending_text, mode, self.remember.isChecked())

    def show_transcript_review(self, transcript: str):
        self.transcript_edit.setText(transcript)
        self.status.setText("Review and confirm the recognized command.")
        self.transcript_box.show(); self.place()

    def _confirm_transcript(self):
        text = self.transcript_edit.text().strip()
        if not text:
            return
        self.transcript_box.hide(); self.place()
        self.transcript_confirmed.emit(text)

    def toggle_compact(self) -> None:
        self.set_compact(not self.compact)

    def set_compact(self, compact: bool) -> None:
        self.compact = bool(compact)
        self.body.setVisible(not self.compact)
        self.btn_compact.setText("+" if self.compact else "–")
        self.place()

    def set_recording(self, active: bool, level: float = 0.0) -> None:
        self.btn_mic.setText("Rec…" if active else "Hold")
        self.dot.setStyleSheet("color:#ff5f56" if active else "color:#44e0eb")
        self.level_bar.setVisible(active)
        self.level_bar.setValue(int(max(0.0, min(1.0, level)) * 100))
        self.place()

    def set_progress(self, done: int, total: int, *, proposals: int = 0, review: int = 0, unresolved: int = 0) -> None:
        pct = int(100 * done / max(1, total))
        self.progress_bar.setValue(max(0, min(100, pct)))
        self.progress_bar.show()
        self.metrics_label.setText(
            f"{done:,} / {total:,}  ·  Proposals: {proposals}  ·  Review: {review}  ·  Unresolved: {unresolved}"
        )
        self.metrics_label.show()
        self.place()

    def set_preview_mode(self, enabled: bool) -> None:
        self.preview_banner.setVisible(enabled)
        self.place()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            target = self._clamp_to_virtual_desktop(event.globalPosition().toPoint() - self._drag_offset)
            self._user_moved = True
            self._saved_pos = target
            self.move(target)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag_offset is not None:
            pos = self.pos()
            self._saved_pos = pos
            self._drag_offset = None
            scr = self.screen()
            self.position_changed.emit(pos.x(), pos.y(), scr.name() if scr else "primary")
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def show_undo_button(self, visible: bool):
        self.btn_undo.setVisible(visible); self.place()

    def show_ask(self, question: str):
        self._ask_kind = "tool"
        self.btn_yes.setText("Approve"); self.btn_no.setText("Decline"); self.btn_chunk_stop.hide()
        self.ask_label.setText(question); self.ask_box.show(); self.btn_stop.show(); self.place()

    @staticmethod
    def chunk_text(info: dict) -> str:
        a, b = info["range"]
        dec = info["decisions"]
        lines = [f"Write drafts for frames {a}–{b}? Reject writes nothing.",
                 f"{info['frames']} frames · {len(info['tracks'])} tracks · "
                 f"{dec.get('accept', 0)} accepted · {dec.get('review', 0)} need review"]
        for t in info["tracks"][:5]:
            lines.append(f"{t['label']} #{t['track_id'][:4]}  {t['frames']}f  "
                         f"conf {t['mean_confidence']:.2f}" + (f"  review {t['review']}" if t["review"] else ""))
        if len(info["tracks"]) > 5:
            lines.append(f"…and {len(info['tracks']) - 5} more tracks")
        return "\n".join(lines)

    def show_chunk_ask(self, info: dict):
        self._ask_kind = "chunk"
        self.btn_yes.setText("Approve chunk"); self.btn_no.setText("Reject chunk"); self.btn_chunk_stop.show()
        self.ask_label.setText(self.chunk_text(info)); self.ask_box.show(); self.btn_stop.show(); self.place()

    def _answer(self, ok: bool):
        kind = self._ask_kind
        self.ask_box.hide(); self.place()
        if kind == "chunk":
            self.chunk_answered.emit("approve" if ok else "reject")
        else:
            self.answered.emit(ok)

    def _stop_chunk(self):
        self.ask_box.hide(); self.place(); self.chunk_answered.emit("stop")

    def set_busy(self, busy: bool):
        self.dot.setStyleSheet("color:#f1c40f" if busy else "color:#2ecc71")
        self.btn_stop.setVisible(busy); self.place()

    def set_status(self, text: str): self.status.setText(text)
    def set_context(self, d: dict):
        bits = [f"task {d['task_id']}" if d.get("task_id") is not None else None,
                f"frame {d['frame']}" if d.get("frame") is not None else None, d.get("selected_label")]
        self.context.setText("screen: " + (", ".join(b for b in bits if b) or "unknown") + f"  ({d.get('source','?')})")
    def set_plan(self, steps: list[dict]):
        self.plan.setText("Plan: " + "  →  ".join(s["describe"] for s in steps)); self.place()


class Controller(QObject):
    """Glue between the session (worker thread) and the widgets (UI thread)."""
    event = Signal(object)
    ask_signal = Signal(str)
    chunk_ask_signal = Signal(object)
    summon_signal = Signal()
    text_signal = Signal(str)

    def __init__(self, session, hud: Hud, overlay: Overlay, voice=None, image_size_for=None):
        super().__init__()
        self.session, self.hud, self.overlay, self.voice = session, hud, overlay, voice
        self.image_size_for = image_size_for
        self._remembered = None
        self._ask_result: Optional[bool] = None
        self._ask_done = threading.Event()
        self._chunk_result: Optional[str] = None
        self._chunk_done = threading.Event()
        session.bus.subscribe(lambda ev: self.event.emit(ev))
        session.ask = self.blocking_ask
        session.ask_chunk = self.blocking_chunk_ask
        self.event.connect(self.on_event)
        self.ask_signal.connect(self.hud.show_ask)
        self.chunk_ask_signal.connect(self.hud.show_chunk_ask)
        self.summon_signal.connect(self.hud.summon)
        self.text_signal.connect(self.submit_text)
        hud.submitted.connect(self.submit_text)
        hud.mode_chosen.connect(self.run)
        hud.answered.connect(self._set_answer)
        hud.chunk_answered.connect(self._set_chunk_answer)
        hud.stop_clicked.connect(self._stop)
        hud.mic_clicked.connect(self.listen)
        if voice is None:
            hud.btn_mic.setEnabled(False); hud.btn_mic.setToolTip("Voice not enabled in agent.yaml")

    # worker thread -> UI thread -> back
    def blocking_ask(self, question: str) -> bool:
        self._ask_done.clear()
        self.ask_signal.emit(question)
        self._ask_done.wait()
        return bool(self._ask_result)

    def _set_answer(self, ok: bool):
        self._ask_result = ok
        self._ask_done.set()

    def blocking_chunk_ask(self, info: dict) -> str:
        self._chunk_done.clear()
        self.chunk_ask_signal.emit(info)
        self._chunk_done.wait()
        return self._chunk_result or "stop"

    def _set_chunk_answer(self, decision: str):
        self._chunk_result = decision
        self._chunk_done.set()

    def _stop(self):
        self.session.stop()
        # Wake a worker blocked behind either approval dialog; Stop must never leave it hanging.
        self._ask_result = False
        self._ask_done.set()
        self._chunk_result = "stop"
        self._chunk_done.set()

    def submit_text(self, text: str):
        if self._remembered:
            self.run(text, self._remembered, True)
        else:
            self.hud.ask_mode(text)

    def run(self, text: str, mode: str, remember: bool):
        from .permissions import Mode
        if remember:
            self._remembered = mode
        m = Mode(mode)
        self.hud.set_busy(True)
        self.overlay.clear(); self.overlay.show()
        threading.Thread(target=self._work, args=(text, m), daemon=True).start()

    def _work(self, text, mode):
        try:
            self.session.handle(text, mode)
        finally:
            self.event.emit(type("E", (), {"kind": "idle", "data": {}})())

    def listen(self):
        if not self.voice:
            return
        self.hud.set_status("Listening…")
        def go():
            try:
                text = self.voice.listen()
            except Exception as exc:
                # Audio devices and model startup are external dependencies;
                # surface failures in the HUD instead of losing the worker
                # thread silently.
                self.event.emit(type("E", (), {
                    "kind": "error", "data": {"message": f"Voice input failed: {exc}"}
                })())
                return
            if text and text.strip():
                self.text_signal.emit(text.strip())
            else:
                self.event.emit(type("E", (), {
                    "kind": "say", "data": {"text": "I didn't hear a command."}
                })())
        threading.Thread(target=go, daemon=True).start()

    def on_event(self, ev):
        k, d = ev.kind, ev.data
        if k == "heard": self.hud.set_status(f"Working on: “{d['text']}”  [{d['mode']}]")
        elif k == "context": self.hud.set_context(d)
        elif k == "plan": self.hud.set_plan(d["steps"])
        elif k == "run_started" and self.image_size_for:
            w, h = self.image_size_for(d["task_id"]); self.overlay.set_image_size(w, h)
        elif k == "frame":
            self.overlay.show_frame(d["frame"], d["shapes"], d["done"], d["total"])
            self.hud.set_status(f"Frame {d['frame']}  ({d['done']}/{d['total']})")
        elif k == "chunk_preview":
            a, b = d["range"]
            self.hud.set_status(f"Chunk {a}–{b} is ready. Approve, reject, or stop.")
        elif k == "chunk_decision":
            a, b = d["range"]
            msg = {"approve": "approved; writing drafts", "reject": "rejected; nothing written",
                   "stop": "stopped; unfinished chunks can be resumed"}[d["decision"]]
            self.hud.set_status(f"Chunk {a}–{b} {msg}.")
        elif k == "say": self.hud.set_status(d["text"])
        elif k == "error": self.hud.set_status("Problem: " + d["message"])
        elif k == "result":
            r = d["result"]
            if d["tool"] == "annotate":
                dec = r.get("decisions", {})
                self.overlay.finish("stopped" if r.get("stopped_early") else "done")
                self.hud.set_status(f"Done: {dec.get('accept',0)} accepted, {dec.get('review',0)} for your review, "
                                    f"{dec.get('reject',0)} rejected. Everything is a draft and can be undone.")
            else:
                self.hud.set_status(str(r))
        elif k == "idle":
            self.hud.set_busy(False)
