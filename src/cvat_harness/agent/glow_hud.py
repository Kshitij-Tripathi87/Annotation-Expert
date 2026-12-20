"""Glowing center-default, freely draggable OLED HUD for local voice & screen perception.

Visual states match the user's three approved reference aesthetics:
- ``listening``: dark pill framed by an animated multi-color rainbow aurora halo + live subtitle.
- ``running``: circular deep-OLED orb with sweeping violet progress arc, bold task title,
  subtitle, elapsed/source line, rounded ``Speak`` pill, and compact step dots.
- ``confirm``: circular deep-OLED orb with glowing emerald rim arc, quoted command,
  circular ``×`` cancel button, and emerald ``✓ Confirm`` pill.
- ``speaking`` / ``idle`` / ``error``: consistent cyan, slate-glow, and coral-amber rim treatments.

Supports dragging from ANY non-button surface across any monitor, preserves user position
across morphs/updates (zero snap-back), persists coordinates via ``position_changed``, and
marks itself ``WDA_EXCLUDEFROMCAPTURE`` on Windows so screen captures never include the HUD.
"""
from __future__ import annotations

import math
import sys
import time
from typing import Optional

from PySide6.QtCore import QPoint, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QConicalGradient,
    QFont,
    QPainter,
    QPen,
)
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

WDA_EXCLUDEFROMCAPTURE = 0x00000011
VALID_STATES = ("idle", "listening", "running", "confirm", "speaking", "error")


def apply_capture_exclusion(widget: QWidget, *, enabled: bool = True) -> bool:
    """Ask Windows DWM to omit this HUD from screen captures (best-effort)."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        hwnd = int(widget.winId())
        flag = WDA_EXCLUDEFROMCAPTURE if enabled else 0
        return bool(ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, flag))
    except Exception:
        return False


class GlowHud(QWidget):
    """Draggable center-default glowing voice & screen perception HUD."""

    speak_pressed = Signal()
    speak_released = Signal()
    speak_clicked = Signal()
    confirm_clicked = Signal()
    confirmation_expired = Signal()
    cancel_clicked = Signal()
    stop_clicked = Signal()
    expand_drawer_clicked = Signal()
    settings_clicked = Signal()
    wake_toggle_clicked = Signal()
    position_changed = Signal(int, int, str)  # x, y, screen_name

    def __init__(
        self,
        *,
        corner: str = "center",
        exclude_from_capture: bool = True,
    ) -> None:
        super().__init__()
        self.setObjectName("glow_hud")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)

        self.corner = corner
        self.exclude_from_capture = exclude_from_capture
        self.state = "idle"
        self.phase = 0.0
        self.audio_level = 0.0
        self.step_index = 0
        self.step_count = 4
        self._started_at: float | None = None
        self._confirm_expires_at: float | None = None
        self._confirm_meta_prefix = ""
        self._title_text = "Project Vision"
        self._subtitle_text = "Hold Ctrl+Alt+K or tap Speak"
        self._meta_text = "Local · Zero credentials"
        self._quote_text = ""
        self._source_label = "LOCAL"
        self._wake_enabled = False

        self._drag_offset: Optional[QPoint] = None
        self._saved_center: Optional[QPoint] = None
        self._user_moved = False

        self._build_controls()

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)  # ~30 FPS only during active states
        self._anim_timer.timeout.connect(self._tick)

        self.set_state("idle")

    def _build_controls(self) -> None:
        self._root = QVBoxLayout(self)
        # Micro-toolbar tucked neatly inside bottom padding ABOVE the rim step dots (zero overlap).
        self._root.setContentsMargins(28, 22, 28, 36)
        self._root.setSpacing(6)

        # Tiny unobtrusive utility row inside top arc (expand drawer / settings / hide)
        self._top_row = QHBoxLayout()
        self._top_row.setSpacing(4)
        self._lbl_badge = QLabel("READY")
        self._lbl_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_badge.setStyleSheet(
            "color:#86e5ec; font-family:'Segoe UI', sans-serif; font-size:11px; font-weight:700; letter-spacing:1.2px; background:transparent;"
        )
        self._top_row.addStretch()
        self._top_row.addWidget(self._lbl_badge)
        self._top_row.addStretch()
        self._root.addLayout(self._top_row)

        self._root.addStretch(1)

        self._lbl_title = QLabel(self._title_text)
        self._lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_title.setWordWrap(True)
        self._lbl_title.setStyleSheet(
            "color:#f8fafc; font-family:'Segoe UI', sans-serif; font-size:18px; font-weight:700; background:transparent;"
        )
        self._root.addWidget(self._lbl_title)

        self._lbl_sub = QLabel(self._subtitle_text)
        self._lbl_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_sub.setWordWrap(True)
        self._lbl_sub.setStyleSheet(
            "color:#cbd5e1; font-family:'Segoe UI', sans-serif; font-size:12.5px; background:transparent;"
        )
        self._root.addWidget(self._lbl_sub)

        self._lbl_meta = QLabel(self._meta_text)
        self._lbl_meta.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_meta.setWordWrap(True)
        self._lbl_meta.setStyleSheet(
            "color:#7e8c9e; font-family:'Segoe UI', sans-serif; font-size:11px; background:transparent;"
        )
        self._root.addWidget(self._lbl_meta)

        self._root.addStretch(1)

        # Action row: Speak pill OR Confirm (x / Confirm) OR Stop pill
        self._btn_row = QHBoxLayout()
        self._btn_row.setSpacing(10)
        self._btn_row.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.btn_cancel = QPushButton("✕")
        self.btn_cancel.setFixedSize(40, 40)
        self.btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_cancel.setStyleSheet(
            "QPushButton{background:#1b2028; color:#d8dee9; border:1px solid #2e3744; border-radius:20px; font-size:15px; font-weight:700;}"
            "QPushButton:hover{background:#2c3440;}"
        )
        self.btn_cancel.clicked.connect(self.cancel_clicked)

        self.btn_confirm = QPushButton("✓  Confirm")
        self.btn_confirm.setFixedHeight(40)
        self.btn_confirm.setMinimumWidth(122)
        self.btn_confirm.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_confirm.setStyleSheet(
            "QPushButton{background:#66d18a; color:#06120b; border:none; border-radius:20px; font-family:'Segoe UI', sans-serif; font-size:13px; font-weight:700; padding:0 18px;}"
            "QPushButton:hover{background:#80dfa0;}"
        )
        self.btn_confirm.clicked.connect(self.confirm_clicked)

        self.btn_speak = QPushButton("🎙  Speak")
        self.btn_speak.setFixedHeight(38)
        self.btn_speak.setMinimumWidth(116)
        self.btn_speak.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_speak.setStyleSheet(
            "QPushButton{background:#131c28; color:#8fd3ff; border:1px solid #274463; border-radius:19px; font-family:'Segoe UI', sans-serif; font-size:13px; font-weight:600; padding:0 16px;}"
            "QPushButton:hover{background:#1a2b40; border-color:#4493f8;}"
        )
        self.btn_speak.pressed.connect(self.speak_pressed)
        self.btn_speak.released.connect(self.speak_released)
        self.btn_speak.clicked.connect(self.speak_clicked)

        self.btn_stop = QPushButton("■  Stop")
        self.btn_stop.setFixedHeight(36)
        self.btn_stop.setMinimumWidth(104)
        self.btn_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop.setStyleSheet(
            "QPushButton{background:#2a171c; color:#ffb4bc; border:1px solid #6b2d38; border-radius:18px; font-family:'Segoe UI', sans-serif; font-size:12.5px; font-weight:600; padding:0 14px;}"
            "QPushButton:hover{background:#3d1f26;}"
        )
        self.btn_stop.clicked.connect(self.stop_clicked)

        self._btn_row.addWidget(self.btn_cancel)
        self._btn_row.addWidget(self.btn_confirm)
        self._btn_row.addWidget(self.btn_speak)
        self._btn_row.addWidget(self.btn_stop)
        self._root.addLayout(self._btn_row)

        # Tiny unobtrusive micro-toolbar for drawer/settings/hide
        self._util_row = QHBoxLayout()
        self._util_row.setSpacing(6)
        self._util_row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for attr, txt, tip, sig in (
            ("btn_drawer", "•••", "Open full inspector drawer", self.expand_drawer_clicked),
            ("btn_settings", "Settings", "Settings", self.settings_clicked),
        ):
            b = QPushButton(txt)
            b.setFixedHeight(18)
            b.setToolTip(tip)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setStyleSheet(
                "QPushButton{background:transparent; color:#7e8c9e; border:none; font-family:'Segoe UI', sans-serif; font-size:10px; padding:0 4px;}"
                "QPushButton:hover{color:#e2e8f0;}"
            )
            b.clicked.connect(sig)
            setattr(self, attr, b)
            self._util_row.addWidget(b)
        self._root.addLayout(self._util_row)

    def _format_confirm_meta(self, remaining: int | None) -> str:
        top_parts = [p for p in (getattr(self, "_confirm_scope_label", ""), f"{remaining}s left" if remaining is not None else "") if p]
        lines = [" · ".join(top_parts)] if top_parts else []
        hash_line = getattr(self, "_confirm_hash_line", "")
        if hash_line:
            lines.append(hash_line)
        return "\n".join(lines)

    def _tick(self) -> None:
        self.phase = (self.phase + 0.045) % 1.0
        if self.state == "running" and self._started_at is not None:
            elapsed = max(0, int(time.monotonic() - self._started_at))
            self._lbl_meta.setText(f"{elapsed}s · {self._source_label}")
        elif self.state == "confirm" and self._confirm_expires_at is not None:
            remaining = int(math.ceil(self._confirm_expires_at - time.monotonic()))
            if remaining <= 0:
                self._confirm_expires_at = None
                self._anim_timer.stop()
                self.confirmation_expired.emit()
                return
            self._lbl_meta.setText(self._format_confirm_meta(remaining))
        self.update()

    def set_wake_enabled(self, enabled: bool) -> None:
        self._wake_enabled = bool(enabled)
        if self.state == "idle":
            self._meta_text = "Wake ON · Local" if enabled else "Local · Zero credentials"
            self._lbl_meta.setText(self._meta_text)
        self.update()

    def set_audio_level(self, level: float) -> None:
        self.audio_level = max(0.0, min(1.0, float(level)))
        self.update()

    def set_state(
        self,
        state: str,
        *,
        title: str | None = None,
        subtitle: str | None = None,
        meta: str | None = None,
        quote: str | None = None,
        step_index: int | None = None,
        scope: str | None = None,
        digest: str | None = None,
        revision: str | None = None,
        expires_in_seconds: int | None = None,
    ) -> None:
        if state not in VALID_STATES:
            raise ValueError(f"Unsupported GlowHud state: {state!r}")
        old_center = self.frameGeometry().center() if self.isVisible() else self._saved_center
        self.state = state
        if step_index is not None:
            self.step_index = max(0, min(self.step_count - 1, int(step_index)))
        if title is not None:
            self._title_text = title
        if subtitle is not None:
            self._subtitle_text = subtitle
        if meta is not None:
            self._meta_text = meta
        if quote is not None:
            self._quote_text = quote

        # Morph size: sleek horizontal rainbow pill for listening (Ref 1), circular OLED orb otherwise (Refs 2–3).
        if state == "listening":
            self.setFixedSize(410, 140)
            self._root.setContentsMargins(28, 18, 28, 16)
            self._lbl_badge.setText("LISTENING · LOCAL MIC")
            self._lbl_badge.setStyleSheet(
                "color:#7ee8fa; font-family:'Segoe UI', sans-serif; font-size:10px; font-weight:700; letter-spacing:1.3px; background:transparent;"
            )
            self._lbl_title.hide()
            self._lbl_sub.setText(subtitle if subtitle is not None else "Speak your command…")
            self._lbl_sub.setStyleSheet(
                "color:#ffffff; font-family:'Segoe UI', sans-serif; font-size:16px; font-weight:600; background:transparent;"
            )
            self._lbl_meta.hide()
            self.btn_cancel.hide(); self.btn_confirm.hide(); self.btn_speak.hide(); self.btn_stop.hide()
            self.btn_drawer.hide(); self.btn_settings.hide()
            self._anim_timer.start()
        else:
            self.setFixedSize(316, 316)
            self._root.setContentsMargins(38, 28, 38, 44)
            self._lbl_title.show()
            self._lbl_meta.show()
            self.btn_drawer.show(); self.btn_settings.show()
            self._lbl_sub.setStyleSheet(
                "color:#cbd5e1; font-family:'Segoe UI', sans-serif; font-size:13px; background:transparent;"
            )
            if state == "idle":
                self._started_at = None
                self._lbl_badge.setText("READY")
                self._lbl_badge.setStyleSheet("color:#7dd3fc; font-size:11px; font-weight:700; letter-spacing:1.4px; background:transparent;")
                self._lbl_title.setText(title or "Project Vision")
                self._lbl_sub.setText(subtitle or "Look at screen · voice ready")
                self._lbl_meta.setText(meta or ("Wake ON · Local" if self._wake_enabled else "Local · Zero credentials"))
                self.btn_cancel.hide(); self.btn_confirm.hide(); self.btn_stop.hide(); self.btn_speak.show()
                self._anim_timer.stop()
            elif state == "running":
                self._started_at = time.monotonic()
                self._lbl_badge.setText("RUNNING")
                self._lbl_badge.setStyleSheet("color:#a78bfa; font-size:11px; font-weight:700; letter-spacing:1.4px; background:transparent;")
                self._lbl_title.setText(title or "Analyzing screen")
                self._lbl_sub.setText(subtitle or "Inspecting context…")
                self._lbl_meta.setText(meta or f"0s · {self._source_label}")
                self.btn_cancel.hide(); self.btn_confirm.hide(); self.btn_speak.show(); self.btn_stop.hide()
                self._anim_timer.start()
            elif state == "confirm":
                self._started_at = None
                self._lbl_badge.setText("CONFIRM ACTION")
                self._lbl_badge.setStyleSheet("color:#7ee0a0; font-size:11px; font-weight:700; letter-spacing:1.4px; background:transparent;")
                self._lbl_title.setText(f"“{self._quote_text or title or 'Run this action?'}”")
                self._lbl_title.setStyleSheet("color:#f8fafc; font-size:15px; font-weight:600; background:transparent;")
                self._confirm_scope_label = (scope or "").strip()
                self._confirm_hash_line = " · ".join(
                    p for p in (
                        f"sha:{digest[:8]}" if digest else "",
                        f"rev:{revision[:8]}" if revision else "",
                    ) if p
                )
                self._confirm_meta_prefix = self._format_confirm_meta(None)
                if expires_in_seconds is not None and expires_in_seconds > 0:
                    capped = min(int(expires_in_seconds), 300)
                    self._confirm_expires_at = time.monotonic() + capped
                    self._lbl_meta.setText(self._format_confirm_meta(capped))
                    self._anim_timer.start()
                else:
                    self._confirm_expires_at = None
                    self._lbl_meta.setText(meta or self._confirm_meta_prefix or "Local supervised gate")
                    self._anim_timer.stop()
                self._lbl_sub.setText(subtitle or "Review scope · click Confirm or say Confirm.")
                self.btn_speak.hide(); self.btn_stop.hide(); self.btn_cancel.show(); self.btn_confirm.show()
            elif state == "speaking":
                self._started_at = None
                self._lbl_badge.setText("SPEAKING")
                self._lbl_badge.setStyleSheet("color:#44e0eb; font-size:11px; font-weight:700; letter-spacing:1.4px; background:transparent;")
                self._lbl_title.setText(title or "Voice reply")
                self._lbl_sub.setText(subtitle or "")
                self._lbl_meta.setText(meta or "Offline Windows TTS")
                self.btn_cancel.hide(); self.btn_confirm.hide(); self.btn_speak.hide(); self.btn_stop.show()
                self._anim_timer.start()
            elif state == "error":
                self._started_at = None
                self._lbl_badge.setText("ATTENTION")
                self._lbl_badge.setStyleSheet("color:#ff8a80; font-size:11px; font-weight:700; letter-spacing:1.4px; background:transparent;")
                self._lbl_title.setText(title or "Voice unavailable")
                self._lbl_sub.setText(subtitle or "Check microphone or settings.")
                self._lbl_meta.setText(meta or "No data sent externally")
                self.btn_cancel.hide(); self.btn_confirm.hide(); self.btn_stop.hide(); self.btn_speak.show()
                self._anim_timer.stop()
            if state != "confirm":
                self._confirm_expires_at = None
                self._confirm_meta_prefix = ""
                self._confirm_scope_label = ""
                self._confirm_hash_line = ""
                self._lbl_title.setStyleSheet("color:#f8fafc; font-size:18px; font-weight:700; background:transparent;")

        if self._user_moved and old_center is not None:
            self._saved_center = old_center
            self.move(self._clamp_top_left(QPoint(old_center.x() - self.width() // 2, old_center.y() - self.height() // 2)))
        else:
            self.place()
        self.update()

    def _clamp_top_left(self, pt: QPoint) -> QPoint:
        screens = QApplication.screens()
        if not screens:
            return pt
        bounds = screens[0].availableGeometry()
        for scr in screens[1:]:
            bounds = bounds.united(scr.availableGeometry())
        cx = max(bounds.left(), min(pt.x(), max(bounds.left(), bounds.right() - self.width())))
        cy = max(bounds.top(), min(pt.y(), max(bounds.top(), bounds.bottom() - self.height())))
        return QPoint(cx, cy)

    def set_saved_position(self, x: int | None, y: int | None) -> None:
        if x is not None and y is not None:
            pt = self._clamp_top_left(QPoint(int(x), int(y)))
            self._saved_center = QPoint(pt.x() + self.width() // 2, pt.y() + self.height() // 2)
            self._user_moved = True
            self.move(pt)
        else:
            self._saved_center = None
            self._user_moved = False

    def reset_to_center(self, screen_rect: Optional[QRect] = None) -> None:
        self.corner = "center"
        self._user_moved = False
        self._saved_center = None
        self.place(screen_rect)

    def place(self, screen_rect: Optional[QRect] = None) -> None:
        if self._user_moved and self._saved_center is not None:
            tl = self._clamp_top_left(
                QPoint(self._saved_center.x() - self.width() // 2, self._saved_center.y() - self.height() // 2)
            )
            self.move(tl)
            return
        r = screen_rect or (
            QApplication.primaryScreen().availableGeometry()
            if QApplication.primaryScreen()
            else QRect(0, 0, 1280, 720)
        )
        if self.corner == "center":
            x = r.center().x() - self.width() // 2
            y = r.center().y() - self.height() // 2
        elif self.corner == "top-center":
            x = r.center().x() - self.width() // 2
            y = r.top() + 24
        else:
            x = r.right() - self.width() - 16 if "right" in self.corner else r.left() + 16
            y = r.top() + 16 if "top" in self.corner else r.bottom() - self.height() - 16
        tl = self._clamp_top_left(QPoint(x, y))
        self._saved_center = QPoint(tl.x() + self.width() // 2, tl.y() + self.height() // 2)
        self.move(tl)

    def summon(self) -> None:
        self.show()
        self.place()
        if self.exclude_from_capture:
            apply_capture_exclusion(self, enabled=True)
        self.raise_()
        self.activateWindow()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self.state == "listening":
            self._paint_aurora_pill(p)
        else:
            self._paint_oled_orb(p)

    def _paint_aurora_pill(self, p: QPainter) -> None:
        rect = QRectF(self.rect()).adjusted(14, 14, -14, -14)
        angle = self.phase * 360.0
        grad = QConicalGradient(rect.center(), angle)
        stops = [
            (0.00, QColor("#ff4b5c")),
            (0.20, QColor("#ffb800")),
            (0.42, QColor("#00e676")),
            (0.62, QColor("#00e5ff")),
            (0.82, QColor("#7c4dff")),
            (1.00, QColor("#ff4b5c")),
        ]
        for pos, col in stops:
            grad.setColorAt(pos, col)
        # Soft multi-pass outer glow.
        for width, alpha in ((18, 42), (10, 88), (4.5, 225)):
            pen = QPen(grad, width)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setOpacity(alpha / 255.0)
            p.drawRoundedRect(rect, 34, 34)
        p.setOpacity(1.0)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(7, 9, 14, 246))
        p.drawRoundedRect(rect, 34, 34)
        # Subtle equalizer dots in listening pill (matching Reference 1).
        if self.state == "listening":
            cx = self.width() / 2.0
            dot_y = rect.top() + 34.0
            p.setPen(Qt.PenStyle.NoPen)
            for i in range(9):
                x = cx + (i - 4) * 12.0
                amp = 0.55 + 0.45 * math.sin(self.phase * 2.0 * math.pi + i * 0.7)
                h = 4.0 + 10.0 * amp * max(0.35, self.audio_level if self.audio_level > 0 else 0.75)
                p.setBrush(QColor(94, 234, 212, int(120 + 120 * amp)))
                p.drawRoundedRect(QRectF(x - 2.2, dot_y - h / 2.0, 4.4, h), 2.2, 2.2)

    def _paint_oled_orb(self, p: QPainter) -> None:
        cx, cy = self.width() / 2.0, self.height() / 2.0
        radius = min(self.width(), self.height()) / 2.0 - 14.0
        orb = QRectF(cx - radius, cy - radius, radius * 2, radius * 2)

        # Base outer glow tint matched to state reference image.
        glow_colors = {
            "idle": QColor(68, 224, 235),
            "running": QColor(167, 139, 250),
            "confirm": QColor(110, 224, 150),
            "speaking": QColor(68, 224, 235),
            "error": QColor(255, 118, 117),
        }
        accent = glow_colors.get(self.state, QColor(68, 224, 235))
        pulse = 0.65 + 0.35 * math.sin(self.phase * 2.0 * math.pi) if self.state in {"speaking", "running"} else 0.7

        for extra, base_alpha in ((12.0, 24), (6.0, 52)):
            p.setPen(QPen(QColor(accent.red(), accent.green(), accent.blue(), int(base_alpha * pulse)), extra))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(orb)

        # Deep OLED black inner disc.
        p.setBrush(QColor(5, 6, 9, 248))
        p.setPen(QPen(QColor(24, 30, 40, 255), 3.0))
        p.drawEllipse(orb)

        # Active rim arc.
        arc_pen = QPen(accent, 5.5)
        arc_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(arc_pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if self.state == "running":
            start = int((90.0 - self.phase * 360.0) * 16)
            p.drawArc(orb.adjusted(2, 2, -2, -2), start, -78 * 16)
        elif self.state == "confirm":
            p.drawArc(orb.adjusted(2, 2, -2, -2), 118 * 16, -240 * 16)
        elif self.state == "speaking":
            p.drawArc(orb.adjusted(2, 2, -2, -2), int((90.0 + self.phase * 360.0) * 16), 140 * 16)
        elif self.state == "error":
            p.drawEllipse(orb.adjusted(2, 2, -2, -2))
        else:
            subtle = QPen(QColor(68, 224, 235, 95), 2.5)
            p.setPen(subtle)
            p.drawEllipse(orb.adjusted(2, 2, -2, -2))

        # Step indicator dots in running / idle state (matching Reference 2 bottom dots).
        if self.state in {"idle", "running"}:
            dot_y = cy + radius - 22
            total_w = (self.step_count - 1) * 14 + 14
            start_x = cx - total_w / 2.0
            p.setPen(Qt.PenStyle.NoPen)
            for i in range(self.step_count):
                if i == self.step_index:
                    p.setBrush(accent)
                    p.drawRoundedRect(QRectF(start_x + i * 14 - 4, dot_y - 3, 14, 6), 3, 3)
                else:
                    p.setBrush(QColor(72, 82, 98, 220))
                    p.drawEllipse(QRectF(start_x + i * 14, dot_y - 3, 6, 6))

    # -- drag anywhere on non-button background across any monitor
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            target = self._clamp_top_left(event.globalPosition().toPoint() - self._drag_offset)
            self._user_moved = True
            self._saved_center = QPoint(target.x() + self.width() // 2, target.y() + self.height() // 2)
            self.move(target)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_offset is not None:
            pos = self.pos()
            self._drag_offset = None
            scr = self.screen()
            self.position_changed.emit(pos.x(), pos.y(), scr.name() if scr else "primary")
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event) -> None:
        menu = QMenu(self)
        presets = [
            ("Center", "center"),
            ("Top Center", "top-center"),
            ("Top Right", "top-right"),
            ("Top Left", "top-left"),
            ("Bottom Right", "bottom-right"),
            ("Bottom Left", "bottom-left"),
        ]
        for label, key in presets:
            act = menu.addAction(label)
            act.triggered.connect(lambda _=False, k=key: self._apply_preset(k))
        menu.addSeparator()
        menu.addAction("Reset to Center").triggered.connect(lambda: self._apply_preset("center"))
        wake_act = menu.addAction("Disable Wake Call" if self._wake_enabled else "Enable Wake Call")
        wake_act.triggered.connect(self.wake_toggle_clicked)
        menu.addAction("Open Inspector Drawer").triggered.connect(self.expand_drawer_clicked)
        menu.addAction("Settings").triggered.connect(self.settings_clicked)
        menu.addAction("Hide to Tray").triggered.connect(self.hide)
        menu.exec(event.globalPos())

    def _apply_preset(self, corner: str) -> None:
        self.corner = corner
        self._user_moved = False
        self._saved_center = None
        self.place()
        scr = self.screen()
        self.position_changed.emit(self.pos().x(), self.pos().y(), scr.name() if scr else "primary")
