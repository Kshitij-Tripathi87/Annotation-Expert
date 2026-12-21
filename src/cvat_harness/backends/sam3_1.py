"""Lazy SAM image/video backend adapters for CVAT-HARNESS.

This module calls the official SAM Python API directly. It does not create an MCP server,
expose a network endpoint, download weights, or grant CVAT write permissions.
"""
from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from ..geometry import box_from_mask
from ..types import RawCandidate


class SamBackendError(RuntimeError):
    """A configured SAM backend is unavailable or returned invalid model output."""


@dataclass(frozen=True)
class CheckpointRef:
    path: str
    sha256: str


@dataclass(frozen=True)
class Sam3BackendConfig:
    """Explicit local artifact references; checkpoint paths never trigger a download."""

    workspace_root: str
    image_checkpoint: CheckpointRef | None = None
    video_checkpoint: CheckpointRef | None = None
    device: str = "cuda"
    image_confidence_threshold: float = 0.5
    video_output_probability_threshold: float = 0.5
    max_num_objects: int = 16
    multiplex_count: int = 16
    use_fa3: bool = False
    use_rope_real: bool = False
    compile: bool = False
    warm_up: bool = False
    async_loading_frames: bool = True


@dataclass(frozen=True)
class VideoMaskPrediction:
    frame_index: int
    object_id: int
    mask: np.ndarray
    box: tuple[int, int, int, int]
    # SAM 3.1 multiplex predictor currently exposes masks/IDs/boxes, not a stable
    # calibrated per-object probability in this adapter. Never invent a score.
    score: float | None = None
    requires_review: bool = True


def _verify_checkpoint(ref: CheckpointRef, *, role: str) -> Path:
    path = Path(ref.path).expanduser().resolve()
    if not path.is_file():
        raise SamBackendError(f"{role} checkpoint does not exist: {path}")
    expected = ref.sha256.strip().lower()
    if len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected):
        raise SamBackendError(f"{role} checkpoint requires a 64-character SHA-256 digest")
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise SamBackendError(f"Could not read {role} checkpoint ({type(exc).__name__})") from None
    if digest.hexdigest() != expected:
        raise SamBackendError(f"{role} checkpoint SHA-256 does not match its signed manifest")
    return path


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _normalize_masks(value: Any) -> list[np.ndarray]:
    masks = _to_numpy(value)
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0, :, :]
    elif masks.ndim == 2:
        masks = masks[None, :, :]
    if masks.ndim != 3:
        raise SamBackendError(f"Expected masks shaped (N,H,W), received {masks.shape}")
    return [np.asarray(mask).astype(bool) for mask in masks]


def _scores(value: Any, count: int) -> list[float]:
    if value is None:
        return [0.0] * count
    values = _to_numpy(value).reshape(-1)
    if len(values) != count:
        raise SamBackendError("SAM returned a different number of masks and confidence scores")
    return [float(item) for item in values]


class Sam3Backend:
    """SAM image segmentation + SAM 3.1 Object Multiplex video propagation.

    The image runtime and video runtime are separate because the image processor and
    video predictor are distinct official model entry points and may have distinct
    checkpoint manifests. Tests can inject small fake factories without importing torch.
    """

    def __init__(
        self,
        config: Sam3BackendConfig,
        *,
        image_runtime_factory: Callable[[Sam3BackendConfig, Path], Any] | None = None,
        video_predictor_factory: Callable[[Sam3BackendConfig, Path], Any] | None = None,
    ):
        if not 0.0 < config.image_confidence_threshold < 1.0:
            raise ValueError("image_confidence_threshold must be between 0 and 1")
        if not 0.0 < config.video_output_probability_threshold < 1.0:
            raise ValueError("video_output_probability_threshold must be between 0 and 1")
        if config.max_num_objects < 1 or config.multiplex_count < 1:
            raise ValueError("SAM video object and multiplex limits must be positive")
        self.config = config
        self._image_factory = image_runtime_factory
        self._video_factory = video_predictor_factory
        self._image_processor: Any = None
        self._video_predictor: Any = None
        self._lock = threading.RLock()
        self._active_sessions: set[str] = set()

    def _load_image_processor(self) -> Any:
        with self._lock:
            if self._image_processor is not None:
                return self._image_processor
            if self.config.image_checkpoint is None:
                raise SamBackendError("No approved image checkpoint is configured")
            checkpoint = _verify_checkpoint(self.config.image_checkpoint, role="SAM image")
            if self._image_factory is not None:
                self._image_processor = self._image_factory(self.config, checkpoint)
            else:
                try:
                    from sam3.model.sam3_image_processor import Sam3Processor
                    from sam3.model_builder import build_sam3_image_model
                except ImportError as exc:
                    raise SamBackendError(
                        "SAM package is not installed in this worker image; install the pinned GPU runtime"
                    ) from None
                model = build_sam3_image_model(
                    checkpoint_path=str(checkpoint),
                    load_from_HF=False,
                    device=self.config.device,
                    eval_mode=True,
                    enable_segmentation=True,
                    enable_inst_interactivity=False,
                    compile=self.config.compile,
                )
                self._image_processor = Sam3Processor(
                    model,
                    device=self.config.device,
                    confidence_threshold=self.config.image_confidence_threshold,
                )
            return self._image_processor

    def _load_video_predictor(self) -> Any:
        with self._lock:
            if self._video_predictor is not None:
                return self._video_predictor
            if self.config.video_checkpoint is None:
                raise SamBackendError("No approved SAM 3.1 video checkpoint is configured")
            if not self.config.device.startswith("cuda"):
                raise SamBackendError(
                    "SAM 3.1 Object Multiplex video inference requires a CUDA worker; "
                    "select an installed CPU/local tracker profile instead"
                )
            checkpoint = _verify_checkpoint(self.config.video_checkpoint, role="SAM 3.1 video")
            if self._video_factory is not None:
                self._video_predictor = self._video_factory(self.config, checkpoint)
            else:
                try:
                    import torch
                    if not torch.cuda.is_available():
                        raise SamBackendError("CUDA runtime is unavailable for SAM 3.1 video inference")
                    if not torch.cuda.is_bf16_supported():
                        raise SamBackendError(
                            "The selected GPU does not support the BF16 runtime required by SAM 3.1 video"
                        )
                    from sam3.model_builder import build_sam3_multiplex_video_predictor
                except ImportError:
                    raise SamBackendError(
                        "SAM 3.1 is not installed in this worker image; install the pinned GPU runtime"
                    ) from None
                self._video_predictor = build_sam3_multiplex_video_predictor(
                    checkpoint_path=str(checkpoint),
                    max_num_objects=self.config.max_num_objects,
                    multiplex_count=self.config.multiplex_count,
                    use_fa3=self.config.use_fa3,
                    use_rope_real=self.config.use_rope_real,
                    compile=self.config.compile,
                    warm_up=self.config.warm_up,
                    async_loading_frames=self.config.async_loading_frames,
                    default_output_prob_thresh=self.config.video_output_probability_threshold,
                )
            return self._video_predictor

    def segment_image(
        self,
        image: np.ndarray,
        *,
        prompt: str,
        label: str,
        positive_box: tuple[int, int, int, int] | None = None,
        negative_box: tuple[int, int, int, int] | None = None,
        confidence_threshold: float | None = None,
    ) -> list[RawCandidate]:
        """Generate mask proposals from a text prompt and optional point-free box hints.

        Boxes are XYXY pixel coordinates and are normalized before calling SAM. The tight
        output box is recomputed from each binary mask, not trusted from model box output.
        """
        frame = np.asarray(image)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise ValueError("SAM image input must be a non-empty HxWx3 RGB array")
        if not prompt.strip() or not label.strip():
            raise ValueError("SAM prompt and CVAT label must be non-empty")
        h, w = frame.shape[:2]
        threshold = self.config.image_confidence_threshold if confidence_threshold is None else confidence_threshold
        if not 0.0 < threshold < 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if np.issubdtype(frame.dtype, np.floating):
            finite = np.nan_to_num(frame, nan=0.0, posinf=255.0, neginf=0.0)
            if finite.size and float(finite.max()) <= 1.0 and float(finite.min()) >= 0.0:
                frame = np.rint(finite * 255.0).astype(np.uint8)
            else:
                frame = np.clip(finite, 0.0, 255.0).astype(np.uint8)
        else:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        try:
            from PIL import Image
        except ImportError:
            raise SamBackendError("Pillow is required by the SAM image adapter") from None

        with self._lock:
            processor = self._load_image_processor()
            state = processor.set_image(Image.fromarray(frame, mode="RGB"))
            for box, positive in ((positive_box, True), (negative_box, False)):
                if box is None:
                    continue
                x1, y1, x2, y2 = (int(v) for v in box)
                if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                    raise ValueError("Geometric prompt box is outside image bounds")
                cx = ((x1 + x2) / 2.0) / w
                cy = ((y1 + y2) / 2.0) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                state = processor.add_geometric_prompt(
                    box=[cx, cy, bw, bh],
                    label=positive,
                    state=state,
                )
            state = processor.set_text_prompt(prompt.strip(), state)
            masks = _normalize_masks(state.get("masks"))
            scores = _scores(state.get("scores"), len(masks))
            output: list[RawCandidate] = []
            for mask, score in zip(masks, scores):
                if mask.shape != (h, w):
                    raise SamBackendError(
                        f"SAM mask dimensions {mask.shape} do not match source frame {(h, w)}"
                    )
                if score < threshold or not mask.any():
                    continue
                box = box_from_mask(mask)
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                output.append(
                    RawCandidate(
                        mask=mask,
                        score=score,
                        label=label,
                        source="sam3_image",
                        model_box=box,
                    )
                )
            return output

    def start_video_session(self, resource_path: str | Path) -> str:
        """Start a SAM 3.1 session over a worker-owned video file or extracted-frame folder."""
        root = Path(self.config.workspace_root).expanduser().resolve()
        path = Path(resource_path).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Assigned worker workspace does not exist: {root}")
        if not path.exists():
            raise FileNotFoundError(f"Video session resource does not exist: {path}")
        try:
            path.relative_to(root)
        except ValueError:
            raise PermissionError("Video resource must be inside the worker's assigned workspace") from None
        with self._lock:
            predictor = self._load_video_predictor()
            result = predictor.handle_request({
                "type": "start_session",
                "resource_path": str(path),
                "offload_video_to_cpu": True,
                "offload_state_to_cpu": False,
            })
            session_id = str(result.get("session_id") or "")
            if not session_id:
                raise SamBackendError("SAM 3.1 did not return a video session ID")
            self._active_sessions.add(session_id)
            return session_id

    def add_video_prompt(
        self,
        session_id: str,
        *,
        frame_index: int,
        text: str | None = None,
        object_id: int | None = None,
        points: list[list[float]] | None = None,
        point_labels: list[int] | None = None,
        box: tuple[int, int, int, int] | None = None,
        image_width: int | None = None,
        image_height: int | None = None,
    ) -> list[VideoMaskPrediction]:
        """Add a seed prompt and return the materialized masks for that frame."""
        if session_id not in self._active_sessions:
            raise SamBackendError("Unknown or expired SAM 3.1 video session")
        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        if not text and points is None and box is None:
            raise ValueError("At least one text, point or box prompt is required")
        if text is not None and (not text.strip() or len(text) > 512):
            raise ValueError("Video text prompt must contain 1 to 512 characters")
        request: dict[str, Any] = {
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": frame_index,
        }
        if text:
            request["text"] = text
        if points is not None:
            if not points or point_labels is None or len(points) != len(point_labels):
                raise ValueError("point_labels must be provided for every point")
            if any(len(point) != 2 or any(not 0.0 <= float(v) <= 1.0 for v in point) for point in points):
                raise ValueError("Video point prompts must use normalized [0,1] image coordinates")
            if any(int(label) not in (0, 1) for label in point_labels):
                raise ValueError("SAM point labels must be 0 (negative) or 1 (positive)")
            request["points"] = points
            request["point_labels"] = point_labels
        if box is not None:
            if not image_width or not image_height:
                raise ValueError("image_width and image_height are required for box prompts")
            x1, y1, x2, y2 = (int(v) for v in box)
            if not (0 <= x1 < x2 <= image_width and 0 <= y1 < y2 <= image_height):
                raise ValueError("video box prompt is outside image bounds")
            request["bounding_boxes"] = [[
                ((x1 + x2) / 2.0) / image_width,
                ((y1 + y2) / 2.0) / image_height,
                (x2 - x1) / image_width,
                (y2 - y1) / image_height,
            ]]
            request["bounding_box_labels"] = [1]
        if object_id is not None:
            if object_id < 0:
                raise ValueError("object_id must be non-negative")
            request["obj_id"] = object_id
        with self._lock:
            predictor = self._load_video_predictor()
            result = predictor.handle_request(request)
        return list(self._normalise_video_output(result))

    def propagate_video(
        self,
        session_id: str,
        *,
        direction: str = "forward",
        start_frame_index: int | None = None,
        max_frames: int | None = None,
        offload_cached_outputs: bool = True,
    ) -> Iterator[VideoMaskPrediction]:
        """Yield per-frame binary masks and stable SAM object IDs from video propagation."""
        if session_id not in self._active_sessions:
            raise SamBackendError("Unknown or expired SAM 3.1 video session")
        if direction not in {"forward", "backward", "both"}:
            raise ValueError("direction must be forward, backward or both")
        request = {
            "type": "propagate_in_video",
            "session_id": session_id,
            "propagation_direction": direction,
            "start_frame_index": start_frame_index,
            "max_frame_num_to_track": max_frames,
            "evict_cached_frame_outputs": offload_cached_outputs,
            "output_prob_thresh": self.config.video_output_probability_threshold,
        }
        with self._lock:
            predictor = self._load_video_predictor()
            stream = predictor.handle_stream_request(request)
            for item in stream:
                yield from self._normalise_video_output(item)

    def _normalise_video_output(self, result: dict[str, Any]) -> Iterator[VideoMaskPrediction]:
        if not isinstance(result, dict):
            raise SamBackendError("SAM 3.1 returned a malformed video result")
        frame_index = int(result.get("frame_index", -1))
        if frame_index < 0:
            raise SamBackendError("SAM 3.1 returned an invalid frame index")
        outputs = result.get("outputs") or {}
        object_ids = _to_numpy(outputs.get("out_obj_ids", [])).reshape(-1)
        masks_value = outputs.get("out_binary_masks")
        if masks_value is None:
            if len(object_ids) == 0:
                return iter(())
            raise SamBackendError("SAM 3.1 video output omitted out_binary_masks")
        masks = _normalize_masks(masks_value)
        if len(masks) != len(object_ids):
            raise SamBackendError("SAM 3.1 returned mismatched object IDs and masks")
        predictions: list[VideoMaskPrediction] = []
        for object_id, mask in zip(object_ids, masks):
            if not mask.any():
                continue
            box = box_from_mask(mask)
            predictions.append(
                VideoMaskPrediction(
                    frame_index=frame_index,
                    object_id=int(object_id),
                    mask=mask,
                    box=box,
                )
            )
        return iter(predictions)

    def close_video_session(self, session_id: str) -> None:
        if session_id not in self._active_sessions:
            return
        try:
            with self._lock:
                if self._video_predictor is not None:
                    self._video_predictor.handle_request({
                        "type": "close_session",
                        "session_id": session_id,
                    })
        finally:
            self._active_sessions.discard(session_id)

    def shutdown(self) -> None:
        """Close all known sessions and release model objects from this worker process."""
        for session_id in list(self._active_sessions):
            self.close_video_session(session_id)
        with self._lock:
            self._image_processor = None
            if self._video_predictor is not None:
                try:
                    self._video_predictor.shutdown()
                finally:
                    self._video_predictor = None
