"""SAM 3 proposer. UNTESTED in the prototype sandbox (needs GPU, checkpoints, Hugging Face access).

API shape follows Meta's public repository README at the time of writing; verify against the
version you install. Boxes returned by the model are kept only for comparison; the harness
recomputes tight boxes from masks.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from ..types import RawCandidate
from .base import register


@register("proposer", "sam3")
class Sam3Proposer:
    def __init__(self, cfg, name: str = "sam3", **_):
        from sam3.model.sam3_image_processor import Sam3Processor   # lazy: heavy optional dependency
        from sam3.model_builder import build_sam3_image_model
        self.cfg, self.name = cfg, name
        self.processor = Sam3Processor(build_sam3_image_model())

    def propose(self, image: np.ndarray, frame_index: int) -> list[RawCandidate]:
        state = self.processor.set_image(Image.fromarray(image))
        out: list[RawCandidate] = []
        for spec in self.cfg.classes:
            res = self.processor.set_text_prompt(state=state, prompt=spec.prompt or spec.name)
            boxes = res.get("boxes")
            for i, (m, s) in enumerate(zip(res["masks"], res["scores"])):
                mask = np.asarray(m).squeeze().astype(bool)
                box = tuple(int(v) for v in boxes[i]) if boxes is not None else None
                out.append(RawCandidate(mask=mask, score=float(s), label=spec.name,
                                        source=self.name, model_box=box))
        return out
