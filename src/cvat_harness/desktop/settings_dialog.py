"""Native Qt Settings dialog editing %APPDATA%\\ProjectVisionHarness\\settings.toml."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .user_settings import UserSettings, save_user_settings


class SettingsDialog(QDialog):
    """Tabbed Settings window for General, Placement, Appearance, Connection, Audio, Overlay, Privacy."""

    settings_saved = Signal(object)

    def __init__(self, settings: UserSettings, parent: QWidget | None = None, *, input_devices: list[str] | None = None):
        super().__init__(parent)
        self.setWindowTitle("Project Vision Harness — Settings")
        self.setMinimumWidth(440)
        self._settings = settings
        root = QVBoxLayout(self)
        tabs = QTabWidget()

        # General
        general = QWidget(); gf = QFormLayout(general)
        self.chk_startup = QCheckBox("Start with Windows")
        self.chk_startup.setChecked(settings.general.start_with_windows)
        self.chk_tray = QCheckBox("Hide to system tray when closed (keeps runs alive)")
        self.chk_tray.setChecked(settings.window.hide_to_tray_on_close)
        self.edit_summon = QLineEdit(settings.hotkeys.summon)
        gf.addRow(self.chk_startup)
        gf.addRow(self.chk_tray)
        gf.addRow("Summon hotkey", self.edit_summon)
        tabs.addTab(general, "General")

        # Placement
        placement = QWidget(); pf = QFormLayout(placement)
        self.cmb_anchor = QComboBox(); self.cmb_anchor.addItems(["free", "center", "active_cvat_window", "primary_screen", "current_monitor"])
        self.cmb_anchor.setCurrentText(settings.window.anchor)
        self.cmb_corner = QComboBox(); self.cmb_corner.addItems(["center", "top-center", "top-right", "top-left", "bottom-right", "bottom-left"])
        self.cmb_corner.setCurrentText(settings.window.corner)
        self.cmb_hud_style = QComboBox(); self.cmb_hud_style.addItems(["glow_orb", "classic_panel"])
        self.cmb_hud_style.setCurrentText(settings.window.hud_style)
        self.spn_ox = QSpinBox(); self.spn_ox.setRange(-2000, 2000); self.spn_ox.setValue(settings.window.offset_x)
        self.spn_oy = QSpinBox(); self.spn_oy.setRange(-2000, 2000); self.spn_oy.setValue(settings.window.offset_y)
        self.spn_w = QSpinBox(); self.spn_w.setRange(260, 560); self.spn_w.setValue(settings.window.width)
        self.chk_top = QCheckBox("Always on top"); self.chk_top.setChecked(settings.window.always_on_top)
        btn_reset_pos = QPushButton("Reset position to center")
        btn_reset_pos.clicked.connect(lambda: (self.cmb_anchor.setCurrentText("free"), self.cmb_corner.setCurrentText("center"), setattr(self._settings.window, "pos_x", None), setattr(self._settings.window, "pos_y", None)))
        pf.addRow("Anchor", self.cmb_anchor)
        pf.addRow("Default placement", self.cmb_corner)
        pf.addRow("HUD style", self.cmb_hud_style)
        pf.addRow("Offset X (px)", self.spn_ox)
        pf.addRow("Offset Y (px)", self.spn_oy)
        pf.addRow("Width (px)", self.spn_w)
        pf.addRow(self.chk_top)
        pf.addRow(btn_reset_pos)
        tabs.addTab(placement, "Placement")

        # Appearance
        appearance = QWidget(); af = QFormLayout(appearance)
        self.chk_compact = QCheckBox("Compact status bar when idle")
        self.chk_compact.setChecked(settings.window.compact_when_idle)
        self.spn_opacity = QDoubleSpinBox(); self.spn_opacity.setRange(0.5, 1.0); self.spn_opacity.setSingleStep(0.02)
        self.spn_opacity.setValue(settings.window.opacity)
        af.addRow(self.chk_compact)
        af.addRow("Panel opacity", self.spn_opacity)
        tabs.addTab(appearance, "Appearance")

        # Connection
        conn = QWidget(); cf = QFormLayout(conn)
        self.edit_server = QLineEdit(settings.general.server_url)
        self.edit_server.setPlaceholderText("https://your-hosted-service.example")
        cf.addRow("Hosted service URL", self.edit_server)
        cf.addRow(QLabel("Credentials are read from PVH_USER_TOKEN or Windows Credential Manager (never stored here)."))
        tabs.addTab(conn, "Connection")

        # Audio
        audio = QWidget(); auf = QFormLayout(audio)
        self.chk_voice = QCheckBox("Enable voice input (PTT / wake call)")
        self.chk_voice.setChecked(settings.voice.enabled)
        self.cmb_provider = QComboBox(); self.cmb_provider.addItems(["local", "sarvam"])
        self.cmb_provider.setCurrentText(settings.voice.provider)
        self.cmb_sarvam_mode = QComboBox(); self.cmb_sarvam_mode.addItems(["codemix", "transcribe", "translate", "verbatim", "translit"])
        self.cmb_sarvam_mode.setCurrentText(settings.voice.sarvam_stt_mode)
        self.cmb_sarvam_lang = QComboBox(); self.cmb_sarvam_lang.addItems(["en-IN", "hi-IN", "bn-IN", "gu-IN", "kn-IN", "ml-IN", "mr-IN", "od-IN", "pa-IN", "ta-IN", "te-IN"])
        self.cmb_sarvam_lang.setCurrentText(settings.voice.sarvam_tts_language)
        self.cmb_sarvam_speaker = QComboBox(); self.cmb_sarvam_speaker.setEditable(True)
        from ..agent.sarvam_voice import CONVERSATIONAL_SPEAKERS
        for spk in CONVERSATIONAL_SPEAKERS:
            self.cmb_sarvam_speaker.addItem(spk)
        self.cmb_sarvam_speaker.setCurrentText(settings.voice.sarvam_tts_speaker)
        self.spn_sarvam_pace = QDoubleSpinBox(); self.spn_sarvam_pace.setRange(0.7, 1.4); self.spn_sarvam_pace.setSingleStep(0.02); self.spn_sarvam_pace.setValue(settings.voice.sarvam_tts_pace)
        self.spn_sarvam_temp = QDoubleSpinBox(); self.spn_sarvam_temp.setRange(0.1, 1.0); self.spn_sarvam_temp.setSingleStep(0.05); self.spn_sarvam_temp.setValue(settings.voice.sarvam_tts_temperature)
        self.chk_sarvam_chat = QCheckBox("Use sarvam-105b-conversations when provider=sarvam")
        self.chk_sarvam_chat.setChecked(settings.voice.sarvam_chat_enabled)
        self.cmb_mic = QComboBox(); self.cmb_mic.setEditable(True)
        self.cmb_mic.addItem("")
        for name in input_devices or []:
            self.cmb_mic.addItem(name)
        self.cmb_mic.setCurrentText(settings.voice.input_device)
        self.edit_ptt = QLineEdit(settings.hotkeys.push_to_talk)
        self.cmb_model = QComboBox(); self.cmb_model.addItems(["base.en", "small.en", "tiny.en"])
        self.cmb_model.setCurrentText(settings.voice.model)
        self.spn_max_s = QSpinBox(); self.spn_max_s.setRange(2, 30); self.spn_max_s.setValue(settings.voice.max_seconds)
        self.chk_local_only = QCheckBox("Load local model files only (no startup download)")
        self.chk_local_only.setChecked(settings.voice.local_files_only)
        auf.addRow(self.chk_voice)
        auf.addRow("Voice provider", self.cmb_provider)
        auf.addRow("Sarvam STT mode", self.cmb_sarvam_mode)
        auf.addRow("Sarvam TTS language", self.cmb_sarvam_lang)
        auf.addRow("Conversational voice", self.cmb_sarvam_speaker)
        auf.addRow("Speaking pace", self.spn_sarvam_pace)
        auf.addRow("Voice warmth (temp)", self.spn_sarvam_temp)
        auf.addRow(self.chk_sarvam_chat)
        auf.addRow("Microphone", self.cmb_mic)
        auf.addRow("PTT hotkey", self.edit_ptt)
        auf.addRow("ASR model (CPU INT8)", self.cmb_model)
        auf.addRow("Max recording (s)", self.spn_max_s)
        auf.addRow(self.chk_local_only)
        self.chk_wake = QCheckBox("Enable opt-in wake call listener (local-only, off by default)")
        self.chk_wake.setChecked(settings.voice.wake_word_enabled)
        self.edit_wake = QLineEdit(settings.voice.wake_phrase)
        self.chk_tts = QCheckBox("Speak replies aloud (Sarvam neural voice or basic offline SAPI5)")
        self.chk_tts.setToolTip("Offline Windows SAPI5 sounds mechanical; select provider=sarvam + allow cloud voice for natural conversational speech.")
        self.chk_tts.setChecked(settings.voice.tts_enabled)
        self.spn_tts_rate = QSpinBox(); self.spn_tts_rate.setRange(-10, 10); self.spn_tts_rate.setValue(settings.voice.tts_rate)
        auf.addRow(self.chk_wake)
        auf.addRow("Wake phrase", self.edit_wake)
        auf.addRow(self.chk_tts)
        auf.addRow("Voice reply rate", self.spn_tts_rate)
        tabs.addTab(audio, "Audio")

        # Overlay
        ov = QWidget(); of = QFormLayout(ov)
        self.chk_tids = QCheckBox("Show track IDs"); self.chk_tids.setChecked(settings.overlay.show_track_ids)
        self.chk_conf = QCheckBox("Show confidence scores"); self.chk_conf.setChecked(settings.overlay.show_confidence)
        self.chk_unres = QCheckBox("Highlight unresolved intervals"); self.chk_unres.setChecked(settings.overlay.show_unresolved)
        self.chk_click = QCheckBox("Click-through outside selection mode"); self.chk_click.setChecked(settings.overlay.click_through)
        of.addRow(self.chk_tids)
        of.addRow(self.chk_conf)
        of.addRow(self.chk_unres)
        of.addRow(self.chk_click)
        tabs.addTab(ov, "Overlay")

        # Privacy
        priv = QWidget(); prf = QFormLayout(priv)
        self.chk_local_audio = QCheckBox("Local audio processing only (no raw audio retained)")
        self.chk_local_audio.setChecked(settings.privacy.local_audio_only)
        self.chk_allow_cloud_voice = QCheckBox("Allow cloud conversational voice (Sarvam AI)")
        self.chk_allow_cloud_voice.setChecked(settings.privacy.allow_cloud_voice)
        self.chk_allow_remote_vlm = QCheckBox("Allow non-loopback VLM URLs (off = strictly local machine)")
        self.chk_allow_remote_vlm.setChecked(settings.privacy.allow_remote_vlm)
        self.edit_local_vlm = QLineEdit(settings.local_agent.vlm_url)
        self.edit_local_vlm_model = QLineEdit(settings.local_agent.vlm_model)
        self.chk_diag = QCheckBox("Enable verbose diagnostic logs")
        self.chk_diag.setChecked(settings.privacy.diagnostic_logs)
        prf.addRow(self.chk_local_audio)
        prf.addRow(self.chk_allow_cloud_voice)
        prf.addRow(self.chk_allow_remote_vlm)
        prf.addRow("Local VLM URL", self.edit_local_vlm)
        prf.addRow("Local VLM model", self.edit_local_vlm_model)
        prf.addRow(self.chk_diag)
        tabs.addTab(priv, "Privacy")

        root.addWidget(tabs)
        btns = QHBoxLayout()
        btns.addStretch()
        btn_cancel = QPushButton("Cancel"); btn_cancel.clicked.connect(self.reject)
        btn_save = QPushButton("Save"); btn_save.clicked.connect(self._save)
        btns.addWidget(btn_cancel); btns.addWidget(btn_save)
        root.addLayout(btns)

    def apply_to_settings(self) -> UserSettings:
        s = self._settings
        s.general.start_with_windows = self.chk_startup.isChecked()
        s.general.server_url = self.edit_server.text().strip()
        s.window.hide_to_tray_on_close = self.chk_tray.isChecked()
        s.window.anchor = self.cmb_anchor.currentText()
        s.window.corner = self.cmb_corner.currentText()
        s.window.hud_style = self.cmb_hud_style.currentText()
        s.window.offset_x = self.spn_ox.value()
        s.window.offset_y = self.spn_oy.value()
        s.window.width = self.spn_w.value()
        s.window.always_on_top = self.chk_top.isChecked()
        s.window.compact_when_idle = self.chk_compact.isChecked()
        s.window.opacity = self.spn_opacity.value()
        s.hotkeys.summon = self.edit_summon.text().strip()
        s.hotkeys.push_to_talk = self.edit_ptt.text().strip()
        s.voice.enabled = self.chk_voice.isChecked()
        s.voice.provider = self.cmb_provider.currentText()
        s.voice.sarvam_stt_mode = self.cmb_sarvam_mode.currentText()
        s.voice.sarvam_tts_language = self.cmb_sarvam_lang.currentText()
        s.voice.sarvam_tts_speaker = self.cmb_sarvam_speaker.currentText().strip() or "simran_en_conversation"
        s.voice.sarvam_tts_pace = float(self.spn_sarvam_pace.value())
        s.voice.sarvam_tts_temperature = float(self.spn_sarvam_temp.value())
        s.voice.sarvam_chat_enabled = self.chk_sarvam_chat.isChecked()
        s.voice.input_device = self.cmb_mic.currentText().strip()
        s.voice.model = self.cmb_model.currentText()
        s.voice.max_seconds = self.spn_max_s.value()
        s.voice.local_files_only = self.chk_local_only.isChecked()
        s.voice.wake_word_enabled = self.chk_wake.isChecked()
        s.voice.wake_phrase = self.edit_wake.text().strip() or "hey vision"
        s.voice.tts_enabled = self.chk_tts.isChecked()
        s.voice.tts_rate = self.spn_tts_rate.value()
        s.overlay.show_track_ids = self.chk_tids.isChecked()
        s.overlay.show_confidence = self.chk_conf.isChecked()
        s.overlay.show_unresolved = self.chk_unres.isChecked()
        s.overlay.click_through = self.chk_click.isChecked()
        s.privacy.local_audio_only = self.chk_local_audio.isChecked()
        s.privacy.allow_cloud_voice = self.chk_allow_cloud_voice.isChecked()
        s.privacy.allow_remote_vlm = self.chk_allow_remote_vlm.isChecked()
        s.local_agent.vlm_url = self.edit_local_vlm.text().strip() or "http://127.0.0.1:1234/v1"
        s.local_agent.vlm_model = self.edit_local_vlm_model.text().strip()
        s.privacy.diagnostic_logs = self.chk_diag.isChecked()
        return s

    def _save(self) -> None:
        updated = self.apply_to_settings()
        save_user_settings(updated)
        self.settings_saved.emit(updated)
        self.accept()
