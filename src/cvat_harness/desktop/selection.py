"""Calibrated coordinate mapping between desktop canvas screen rect and source image pixels."""
from __future__ import annotations

from dataclasses import dataclass

from ..server.contracts import SelectionBox


@dataclass(frozen=True)
class CalibratedCanvas:
    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Calibrated canvas width and height must be positive")


def screen_rect_to_image_box(
    screen_box: tuple[int, int, int, int],
    canvas: CalibratedCanvas,
    image_width: int,
    image_height: int,
    frame: int,
) -> SelectionBox:
    """Map a screen-space drag rectangle into authoritative image pixel coordinates."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Authoritative image dimensions must be positive")
    scale = min(canvas.width / image_width, canvas.height / image_height)
    ox = canvas.x + (canvas.width - image_width * scale) / 2.0
    oy = canvas.y + (canvas.height - image_height * scale) / 2.0

    sx1, sy1, sx2, sy2 = screen_box
    x_lo, x_hi = min(sx1, sx2), max(sx1, sx2)
    y_lo, y_hi = min(sy1, sy2), max(sy1, sy2)

    ix1 = int(max(0, min(image_width, round((x_lo - ox) / scale))))
    iy1 = int(max(0, min(image_height, round((y_lo - oy) / scale))))
    ix2 = int(max(0, min(image_width, round((x_hi - ox) / scale))))
    iy2 = int(max(0, min(image_height, round((y_hi - oy) / scale))))
    return SelectionBox(
        x1=ix1,
        y1=iy1,
        x2=ix2,
        y2=iy2,
        frame=frame,
        image_width=image_width,
        image_height=image_height,
    )
