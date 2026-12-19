"""Renders the HUD and overlay offscreen on top of a SIMULATED annotation screen (not real CVAT)."""
import os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtCore import QRect
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from cvat_harness.agent.app import build_session
from cvat_harness.agent.permissions import Mode
from cvat_harness.agent.ui import Controller, Hud, Overlay
from cvat_harness.config import load_config
from cvat_harness.demo import default_config_path

W, H = 1280, 720
app = QApplication([])
cfg = load_config(default_config_path())
sess, adapter = build_session(cfg, {"audit_log": "/tmp/preview_audit.jsonl"}, demo=True)
canvas = QRect(180, 70, 900, 560)
hud, ov = Hud("top-right"), Overlay(QRect(0, 0, W, H))
ov.set_canvas(canvas)
ctl = Controller(sess, hud, ov, None, lambda t: (300, 300))
sess.ask = lambda d: True

bg = Image.new("RGBA", (W, H), (34, 38, 44, 255))
d = ImageDraw.Draw(bg)
d.rectangle([0, 0, W, 44], fill=(24, 27, 32, 255)); d.text((16, 14), "CVAT (simulated screen, not the real UI)   |   Task 1  Job 1", fill=(190, 200, 210, 255))
d.rectangle([0, 44, 160, H], fill=(28, 31, 36, 255)); d.text((14, 60), "Objects\nLabels\nIssues", fill=(150, 160, 170, 255))
frame = adapter.get_frames(1)[11]
s = min(canvas.width() / 300, canvas.height() / 300)
fw = int(300 * s); fimg = Image.fromarray(frame).resize((fw, fw))
bg.paste(fimg.convert("RGBA"), (canvas.x() + (canvas.width() - fw) // 2, canvas.y() + (canvas.height() - fw) // 2))

sess.handle("annotate the balls and crates in frames 0 to 11", Mode.AUTONOMOUS)
app.processEvents()
ov.set_image_size(300, 300)
last = [e for e in sess.bus.history if e.kind == "frame"][-1]
ov.show_frame(last.data["frame"], last.data["shapes"], last.data["done"], last.data["total"])
hud.show(); hud.set_busy(False); hud.place(QRect(0, 0, W, H))

def qimg_to_pil(w):
    im = w.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    return Image.frombytes("RGBA", (im.width(), im.height()), bytes(im.constBits()))
out = Image.alpha_composite(bg, qimg_to_pil(ov))
h = qimg_to_pil(hud)
out.alpha_composite(h, (hud.x(), hud.y()))
out.convert("RGB").save(sys.argv[1] if len(sys.argv) > 1 else "preview.png")
print("saved")
