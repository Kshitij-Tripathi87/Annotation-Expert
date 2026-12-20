"""CVAT access behind one interface.

The SDK adapter deliberately keeps the SDK import lazy.  CVAT SDK releases have
changed their model constructors a few times, so the implementation uses the
stable task facade and small compatibility helpers for model objects and dicts.
"""
from __future__ import annotations

import copy
import os
import re
from typing import Protocol

import numpy as np

Shape = dict   # {"label": str, "mask": bool ndarray, "box": (x1,y1,x2,y2), "attributes": {...}}


class AnnotationAdapter(Protocol):
    def get_frames(self, task_id: int) -> list[np.ndarray]: ...
    def existing_shapes(self, task_id: int, frame: int) -> list[Shape]: ...
    def write_shapes(self, task_id: int, frame: int, shapes: list[Shape]) -> None: ...
    def snapshot(self, task_id: int) -> dict[int, tuple[list[Shape], list[Shape]]]: ...
    def gold(self, task_id: int) -> dict[int, list[Shape]]: ...
    def save_state(self, task_id: int): ...
    def restore_state(self, task_id: int, state) -> None: ...


class MockCVAT:
    """In-memory stand-in with the same contract. Used by tests, the demo and local development."""

    def __init__(self):
        self.tasks: dict[int, dict] = {}
        self._next_id = 1
        self.inject_write_timeout = False
        self.inject_readback_mismatch = False

    def add_task(self, task_id, frames, human=None, gold=None):
        self.tasks[task_id] = {"frames": frames, "human": human or {}, "gold": gold or {},
                               "predicted": {}, "current": {}, "annotations": {}}

    def get_frame(self, task_id: int, frame: int) -> np.ndarray:
        return self.tasks[task_id]["frames"][int(frame)]

    def get_label_names(self, task_id: int) -> list[str]:
        seen: set[str] = set()
        t = self.tasks[task_id]
        for bucket in (t.get("gold", {}), t.get("human", {})):
            for shapes in bucket.values():
                for s in shapes:
                    if s.get("label"):
                        seen.add(str(s["label"]))
        for ann in t.get("annotations", {}).values():
            if ann.get("label"):
                seen.add(str(ann["label"]))
        return sorted(seen)

    def inspect_task_metadata(self, task_id: int) -> dict:
        t = self.tasks[task_id]
        frames = t["frames"]
        h, w = (int(frames[0].shape[0]), int(frames[0].shape[1])) if frames else (0, 0)
        return {
            "task_id": int(task_id),
            "name": f"mock-task-{task_id}",
            "frame_count": len(frames),
            "frame_width": w,
            "frame_height": h,
            "labels": self.get_label_names(task_id),
            "missing_harness_attributes": [],
            "writable_canary": True,
            "dimension": "2d",
        }

    def get_frames(self, task_id):
        return self.tasks[task_id]["frames"]

    def iter_frames(self, task_id: int, start: int = 0, end: int | None = None, chunk_size: int = 300):
        """Yield bounded (chunk_start, chunk_end, frames_list) slices without copying the full task."""
        frames = self.tasks[task_id]["frames"]
        lo = max(0, int(start))
        hi = len(frames) - 1 if end is None else min(len(frames) - 1, int(end))
        for a in range(lo, hi + 1, max(1, int(chunk_size))):
            b = min(hi, a + chunk_size - 1)
            yield a, b, list(frames[a : b + 1])

    def read_annotations(self, task_id: int, frame: int) -> list[dict]:
        t = self.tasks[task_id]
        rows = [copy.deepcopy(a) for a in t["annotations"].values() if int(a["frame"]) == int(frame)]
        for idx, h in enumerate(t["human"].get(frame, [])):
            box = [int(v) for v in h["box"]]
            rows.append({
                "id": h.get("id", -(frame * 1000 + idx + 1)),
                "frame": int(frame),
                "label": h["label"],
                "type": "rectangle",
                "points": list(h.get("points", box)),
                "box": box,
                "attributes": copy.deepcopy(h.get("attributes", {"source": "human"})),
            })
        return rows

    def create_draft_shapes(self, task_id: int, shapes: list[dict]) -> list[dict]:
        if self.inject_write_timeout:
            raise TimeoutError("Simulated CVAT write timeout (outcome unknown)")
        t = self.tasks[task_id]
        created: list[dict] = []
        for s in shapes:
            sid = self._next_id
            self._next_id += 1
            shape_type = str(s.get("type", "rectangle"))
            points = [float(v) for v in s.get("points", s.get("box", []))]
            rec = {
                "id": sid,
                "frame": int(s["frame"]),
                "label": str(s["label"]),
                "type": shape_type,
                "points": points,
                "attributes": copy.deepcopy(s.get("attributes", {})),
            }
            if shape_type == "rectangle":
                rec["box"] = [int(v) for v in points[:4]]
            elif "box" in s:
                rec["box"] = [int(v) for v in s["box"]]
            stored = copy.deepcopy(rec)
            if self.inject_readback_mismatch:
                if "points" in stored and stored["type"] == "rectangle":
                    stored["points"][0] += 5
                if "box" in stored:
                    stored["box"][0] += 5
            t["annotations"][sid] = stored
            created.append(rec)
        return created

    def delete_annotations_by_ids(self, task_id: int, ids: list[int]) -> None:
        t = self.tasks[task_id]
        for sid in ids:
            t["annotations"].pop(int(sid), None)

    def simulate_human_edit(self, task_id: int, annotation_id: int, *, box=None, label=None) -> None:
        """Mutate an existing agent-created shape to simulate a human edit after write."""
        ann = self.tasks[task_id]["annotations"][int(annotation_id)]
        if box is not None:
            ann["box"] = [int(v) for v in box]
            if ann.get("type", "rectangle") == "rectangle":
                ann["points"] = [int(v) for v in box]
        if label is not None:
            ann["label"] = str(label)

    def existing_shapes(self, task_id, frame):
        return self.tasks[task_id]["human"].get(frame, [])

    def write_shapes(self, task_id, frame, shapes):
        t = self.tasks[task_id]
        t["predicted"][frame] = copy.deepcopy(shapes)
        t["current"][frame] = copy.deepcopy(shapes)

    def human_edit(self, task_id, frame, shapes):
        """Simulate an annotator saving corrected shapes."""
        self.tasks[task_id]["current"][frame] = shapes

    def snapshot(self, task_id):
        t = self.tasks[task_id]
        return {f: (t["predicted"].get(f, []), t["current"].get(f, [])) for f in set(t["predicted"]) | set(t["current"])}

    def gold(self, task_id):
        return self.tasks[task_id]["gold"]

    def save_state(self, task_id):
        t = self.tasks[task_id]
        return copy.deepcopy({"predicted": t["predicted"], "current": t["current"]})

    def restore_state(self, task_id, state):
        t = self.tasks[task_id]
        t["predicted"], t["current"] = copy.deepcopy(state["predicted"]), copy.deepcopy(state["current"])


class CvatSdkAdapter:
    """Adapter for the CVAT SDK task facade.

    Writes only through documented SDK objects, never overwrites human shapes (existing shapes are
    read and excluded upstream), and tags each shape with attributes so reviewers can sort by doubt.
    Requires labels in the CVAT project to carry attributes: needs_review (checkbox),
    confidence (number), source (text).
    """

    def __init__(self, host: str, token: str | None = None, user: str | None = None,
                 password: str | None = None, org: str | None = None,
                 ground_truth_task_id: int | None = None, ground_truth_job_id: int | None = None, **_):
        from cvat_sdk import make_client      # lazy import: optional dependency
        self.client = make_client(host=host, credentials=(user, password) if user else None)
        if token:
            self.client.api_client.set_default_header("Authorization", f"Token {token}")
        if org:
            self.client.organization_slug = org
        self.ground_truth_task_id = ground_truth_task_id
        self.ground_truth_job_id = ground_truth_job_id

    @staticmethod
    def _get(obj, name, default=None):
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)

    def _task(self, task_id):
        return self.client.tasks.retrieve(int(task_id))

    def _labels(self, task):
        labels = task.get_labels() if hasattr(task, "get_labels") else self._get(task, "labels", [])
        return list(labels or [])

    def _label_maps(self, task):
        labels = self._labels(task)
        by_id = {self._get(x, "id"): self._get(x, "name") for x in labels}
        by_name = {v: k for k, v in by_id.items() if v is not None}
        return by_id, by_name

    def _attribute_specs(self, task, label_id):
        """Return attribute name -> spec id for a task label (SDK/dict tolerant)."""
        for label in self._labels(task):
            if self._get(label, "id") != label_id:
                continue
            attrs = self._get(label, "attributes", []) or []
            out = {}
            for spec in attrs:
                sid = self._get(spec, "id", self._get(spec, "spec_id"))
                name = self._get(spec, "name")
                if sid is not None and name:
                    out[str(name)] = sid
            return out
        return {}

    def _annotation_shapes(self, task):
        ann = task.get_annotations() if hasattr(task, "get_annotations") else {}
        shapes = self._get(ann, "shapes", ann if isinstance(ann, list) else [])
        return list(shapes or [])

    def _attribute_names(self, task):
        """Build the SDK attribute-spec-id to name map for all task labels."""
        out = {}
        for label in self._labels(task):
            for spec in self._get(label, "attributes", []) or []:
                sid = self._get(spec, "id", self._get(spec, "spec_id"))
                name = self._get(spec, "name")
                if sid is not None and name:
                    out[str(sid)] = str(name)
        return out

    @staticmethod
    def _attributes(shape, names=None):
        attrs = CvatSdkAdapter._get(shape, "attributes", {}) or {}
        if isinstance(attrs, list):
            out = {}
            for a in attrs:
                sid = CvatSdkAdapter._get(a, "spec_id", CvatSdkAdapter._get(a, "id"))
                val = CvatSdkAdapter._get(a, "value", CvatSdkAdapter._get(a, "name"))
                if sid is not None:
                    out[(names or {}).get(str(sid), str(sid))] = val
            return out
        if isinstance(attrs, dict):
            names = names or {}
            return {names.get(str(key), str(key)): value for key, value in attrs.items()}
        return {}

    @staticmethod
    def _is_harness_shape(shape, attribute_names):
        attrs = CvatSdkAdapter._attributes(shape, attribute_names)
        return bool(attrs.get("run_id")) or str(attrs.get("source", "")).lower() in {
            "harness", "agent", "cvat-harness"
        }

    def _decode_shape(self, shape, by_id, attribute_names=None):
        typ = str(self._get(shape, "type", "rectangle")).lower()
        pts = list(self._get(shape, "points", []) or [])
        label = self._get(shape, "label")
        if label is None:
            label = by_id.get(self._get(shape, "label_id"), str(self._get(shape, "label_id", "")))
        if typ in ("rectangle", "box") and len(pts) >= 4:
            box = tuple(float(x) for x in pts[:4])
            typ = "rectangle"
        elif typ in ("polygon", "polyline") and len(pts) >= 6:
            xs, ys = pts[0::2], pts[1::2]
            box = (min(xs), min(ys), max(xs) + 1, max(ys) + 1)
            typ = "polygon" if typ == "polygon" else "polyline"
        elif typ == "mask" and len(pts) >= 5:
            x1, y1, x2, y2 = (float(v) for v in pts[-4:])
            box = (x1, y1, x2 + 1, y2 + 1)
        else:
            return None
        return {
            "label": label,
            "type": typ,
            "points": [float(v) for v in pts],
            "box": box,
            "mask": None,
            "attributes": self._attributes(shape, attribute_names),
            "id": self._get(shape, "id"),
            "frame": self._get(shape, "frame"),
        }

    def get_frame(self, task_id: int, frame: int) -> np.ndarray:
        """Fetch one original-quality RGB frame without downloading the complete task."""
        import io
        from PIL import Image

        task = self._task(task_id)
        info = task.get_frames_info()
        if frame < 0 or frame >= len(info):
            raise IndexError(f"frame {frame} is outside task {task_id}")
        return np.array(
            Image.open(io.BytesIO(task.get_frame(int(frame), quality="original").read())).convert("RGB")
        )

    def iter_frames(
        self,
        task_id: int,
        start: int = 0,
        end: int | None = None,
        chunk_size: int = 300,
    ):
        """Yield bounded original-quality frame chunks; never materialize a whole video."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        task = self._task(task_id)
        frame_count = len(task.get_frames_info())
        lo = max(0, int(start))
        hi = frame_count - 1 if end is None else min(frame_count - 1, int(end))
        if lo > hi:
            return
        for chunk_start in range(lo, hi + 1, chunk_size):
            chunk_end = min(hi, chunk_start + chunk_size - 1)
            images = []
            for frame_index in range(chunk_start, chunk_end + 1):
                images.append(self.get_frame(task_id, frame_index))
            yield chunk_start, chunk_end, images

    def get_frames(self, task_id):
        """Compatibility helper for small tasks; production workers must use iter_frames."""
        task = self._task(task_id)
        n = len(task.get_frames_info())
        return [self.get_frame(task_id, index) for index in range(n)]

    def get_label_names(self, task_id: int) -> list[str]:
        task = self._task(task_id)
        return sorted(
            str(self._get(label, "name"))
            for label in self._labels(task)
            if self._get(label, "name")
        )

    def inspect_task_metadata(self, task_id: int) -> dict:
        """Inspect CVAT task schema, frame bounds, and required harness write attributes."""
        required_attrs = {"run_id", "source", "needs_review", "confidence", "track_id"}
        task = self._task(task_id)
        labels_raw = self._labels(task)
        label_names = sorted(str(self._get(lbl, "name")) for lbl in labels_raw if self._get(lbl, "name"))
        missing_by_label: dict[str, list[str]] = {}
        for lbl in labels_raw:
            lname = str(self._get(lbl, "name") or "")
            if not lname:
                continue
            lid = self._get(lbl, "id")
            specs = self._attribute_specs(task, lid)
            missing = sorted(required_attrs - set(specs))
            if missing:
                missing_by_label[lname] = missing
        info = task.get_frames_info() if hasattr(task, "get_frames_info") else []
        first_w = int(self._get(info[0], "width", 0)) if info else 0
        first_h = int(self._get(info[0], "height", 0)) if info else 0
        dim = str(self._get(task, "dimension", "2d") or "2d").lower()
        return {
            "task_id": int(task_id),
            "name": str(self._get(task, "name", f"task-{task_id}")),
            "frame_count": len(info),
            "frame_width": first_w,
            "frame_height": first_h,
            "labels": label_names,
            "missing_harness_attributes": missing_by_label,
            "writable_canary": bool(label_names) and not missing_by_label,
            "dimension": dim,
        }

    def ensure_project_and_task(
        self,
        *,
        project_name: str,
        task_name: str,
        labels: list[str],
        image_paths: list[str],
        with_harness_attributes: bool = False,
        dimension: str = "2d",
    ) -> dict:
        """Create a CVAT project/task for defense dataset provisioning (optional harness attrs)."""
        from cvat_sdk import models

        def _label_spec(name: str) -> dict:
            attrs = []
            if with_harness_attributes:
                attrs = [
                    {"name": "run_id", "mutable": False, "input_type": "text", "default_value": "", "values": [""]},
                    {"name": "source", "mutable": False, "input_type": "text", "default_value": "agent", "values": ["agent"]},
                    {"name": "needs_review", "mutable": True, "input_type": "checkbox", "default_value": "true", "values": ["false", "true"]},
                    {"name": "confidence", "mutable": False, "input_type": "text", "default_value": "0.0", "values": ["0.0"]},
                    {"name": "track_id", "mutable": False, "input_type": "text", "default_value": "", "values": [""]},
                ]
            return {"name": name, "attributes": attrs}

        proj = self.client.projects.create(
            spec=models.ProjectWriteRequest(
                name=project_name,
                labels=[models.PatchedLabelRequest(**_label_spec(lbl)) for lbl in labels],
            )
        )
        task = self.client.tasks.create_from_data(
            spec=models.TaskWriteRequest(
                name=task_name,
                project_id=int(proj.id),
            ),
            resources=[str(p) for p in image_paths],
        )
        jobs = list(task.get_jobs()) if hasattr(task, "get_jobs") else []
        job_id = int(self._get(jobs[0], "id", 0)) if jobs else 0
        return {"project_id": int(proj.id), "task_id": int(task.id), "job_id": job_id, "dimension": dimension}

    def existing_shapes(self, task_id, frame):
        task = self._task(task_id)
        by_id, _ = self._label_maps(task)
        attribute_names = self._attribute_names(task)
        out = []
        for shape in self._annotation_shapes(task):
            if int(self._get(shape, "frame", -1)) != int(frame):
                continue
            decoded = self._decode_shape(shape, by_id, attribute_names)
            if decoded:
                out.append(decoded)
        return out

    def read_annotations(self, task_id: int, frame: int) -> list[dict]:
        """Read server shapes for one frame, retaining mask/polygon points for digests."""
        task = self._task(task_id)
        by_id, _ = self._label_maps(task)
        attribute_names = self._attribute_names(task)
        output = []
        for shape in self._annotation_shapes(task):
            if int(self._get(shape, "frame", -1)) != int(frame):
                continue
            decoded = self._decode_shape(shape, by_id, attribute_names)
            if decoded is not None:
                output.append(decoded)
        return output

    def create_draft_shapes(self, task_id: int, shapes: list[dict]) -> list[dict]:
        """Create explicit rectangle/mask/polygon shapes using CVAT's partial-update API."""
        if not shapes:
            return []
        task = self._task(task_id)
        _, label_ids = self._label_maps(task)
        try:
            from cvat_sdk import models
        except (ImportError, AttributeError):
            raise RuntimeError("cvat-sdk is required for annotation writeback") from None

        requests = []
        expected = []
        for shape in shapes:
            label = str(shape.get("label") or "")
            label_id = label_ids.get(label)
            if label_id is None:
                raise ValueError(f"label {label!r} is not present in CVAT task {task_id}")
            shape_type = str(shape.get("type", "rectangle"))
            if shape_type not in {"rectangle", "mask", "polygon"}:
                raise ValueError(f"unsupported CVAT geometry type {shape_type!r}")
            points = [float(value) for value in shape.get("points", [])]
            minimum = 4 if shape_type == "rectangle" else (5 if shape_type == "mask" else 6)
            if len(points) < minimum or (shape_type == "polygon" and len(points) % 2):
                raise ValueError(f"invalid {shape_type} geometry points")
            attrs = dict(shape.get("attributes", {}) or {})
            required_attrs = {"run_id", "source", "needs_review", "confidence", "track_id"}
            if not attrs.get("run_id"):
                raise ValueError("CVAT draft shapes must include run_id for safe ownership and undo")
            specs = self._attribute_specs(task, label_id)
            missing_attrs = sorted(required_attrs - set(specs))
            if missing_attrs:
                raise ValueError(
                    f"CVAT label {label!r} is missing required CVAT-HARNESS attributes: {missing_attrs}"
                )
            encoded_attrs = []
            attr_cls = getattr(models, "AttributeValRequest", None)
            for name, value in attrs.items():
                spec_id = specs.get(str(name))
                if spec_id is None:
                    continue
                item = {
                    "spec_id": spec_id,
                    "value": str(value).lower() if isinstance(value, bool) else str(value),
                }
                encoded_attrs.append(attr_cls(**item) if attr_cls else item)
            requests.append(models.LabeledShapeRequest(
                frame=int(shape["frame"]),
                label_id=int(label_id),
                type=shape_type,
                points=points,
                attributes=encoded_attrs,
            ))
            expected.append({
                "frame": int(shape["frame"]),
                "label": label,
                "type": shape_type,
                "points": points,
                "attributes": attrs,
            })

        patch = models.PatchedLabeledDataRequest(shapes=requests)
        # The low-level API returns the created LabeledData including server-assigned IDs;
        # the high-level Task.update_annotations wrapper intentionally discards that response.
        created_data, _response = self.client.api_client.tasks_api.partial_update_annotations(
            id=int(task_id),
            action="create",
            patched_labeled_data_request=patch,
        )
        created_shapes = list(self._get(created_data, "shapes", []) or [])
        if len(created_shapes) != len(expected):
            raise RuntimeError(
                "CVAT create response count did not match the approved shape payload; "
                "writeback must enter reconciliation"
            )
        output = []
        for created in created_shapes:
            decoded = self._decode_shape(
                created,
                {self._get(label, "id"): self._get(label, "name") for label in self._labels(task)},
                self._attribute_names(task),
            )
            if decoded is None or decoded.get("id") is None:
                raise RuntimeError(
                    "CVAT create response omitted a readable annotation ID; writeback must reconcile"
                )
            output.append(decoded)
        return output

    def delete_annotations_by_ids(self, task_id: int, ids: list[int]) -> None:
        """Delete only specified server IDs through the official SDK."""
        if not ids:
            return
        task = self._task(task_id)
        task.remove_annotations(ids=[int(value) for value in ids])

    def write_shapes(self, task_id, frame, shapes):
        task = self._task(task_id)
        _, by_name = self._label_maps(task)
        requests = []
        try:
            from cvat_sdk import models
            request_cls = models.LabeledShapeRequest
            attr_cls = getattr(models, "AttributeValRequest", None)
        except (ImportError, AttributeError):
            request_cls = None
            attr_cls = None
        for s in shapes:
            box = s.get("box")
            if not box or len(box) != 4:
                continue
            label = s.get("label") or s.get("final_class")
            if label not in by_name:
                raise ValueError(f"label {label!r} is not present in CVAT task {task_id}")
            attrs = s.get("attributes", {}) or {}
            specs = self._attribute_specs(task, by_name[label])
            encoded_attrs = []
            for name, value in attrs.items():
                spec_id = specs.get(str(name))
                if spec_id is None:
                    continue
                item = {"spec_id": spec_id, "value": str(value).lower() if isinstance(value, bool) else str(value)}
                encoded_attrs.append(attr_cls(**item) if attr_cls else item)
            kwargs = {"frame": int(frame), "label_id": by_name[label], "type": "rectangle",
                      "points": [float(v) for v in box], "attributes": encoded_attrs}
            if request_cls:
                try:
                    requests.append(request_cls(**kwargs))
                except TypeError:
                    requests.append(request_cls(frame=kwargs["frame"], label_id=kwargs["label_id"],
                                                type=kwargs["type"], points=kwargs["points"]))
            else:
                requests.append(kwargs)
        if not requests:
            return
        # Current cvat-sdk uses ``create_params=``; older releases accepted
        # the list as a positional argument or exposed a ``shapes=`` keyword.
        # Prefer the documented keyword and only fall back when the installed
        # SDK rejects that signature.
        try:
            task.update_annotations({}, create_params=requests)
        except TypeError:
            try:
                task.update_annotations({}, requests)
            except TypeError:
                try:
                    task.update_annotations(shapes=requests)
                except TypeError:
                    task.update_annotations(requests)

    def snapshot(self, task_id):
        task = self._task(task_id)
        by_id, _ = self._label_maps(task)
        attribute_names = self._attribute_names(task)
        result = {}
        for shape in self._annotation_shapes(task):
            decoded = self._decode_shape(shape, by_id, attribute_names)
            if not decoded:
                continue
            frame = int(decoded.get("frame", 0))
            result.setdefault(frame, ([], []))[1].append(decoded)
            if self._is_harness_shape(shape, attribute_names):
                result[frame][0].append(decoded)
        return result

    def gold(self, task_id):
        source_id = self.ground_truth_task_id or task_id
        if self.ground_truth_job_id is not None and hasattr(self.client, "jobs"):
            source = self.client.jobs.retrieve(int(self.ground_truth_job_id))
        else:
            source = self._task(source_id)
        by_id, _ = self._label_maps(source)
        attribute_names = self._attribute_names(source)
        out = {}
        for shape in self._annotation_shapes(source):
            decoded = self._decode_shape(shape, by_id, attribute_names)
            if decoded:
                out.setdefault(int(decoded.get("frame", 0)), []).append(decoded)
        return out

    def save_state(self, task_id):
        task = self._task(task_id)
        attribute_names = self._attribute_names(task)
        # The harness only appends draft shapes. Keep only those shapes in the
        # undo record so a later undo can never delete or rewrite human work.
        return copy.deepcopy([s for s in self._annotation_shapes(task)
                              if self._is_harness_shape(s, attribute_names)])

    @staticmethod
    def _model_dict(value):
        if isinstance(value, dict):
            return copy.deepcopy(value)
        if hasattr(value, "to_dict"):
            return copy.deepcopy(value.to_dict())
        if hasattr(value, "openapi_types"):
            return {name: copy.deepcopy(getattr(value, name, None))
                    for name in value.openapi_types if getattr(value, name, None) is not None}
        raise TypeError(f"cannot safely restore CVAT annotation model {type(value).__name__}")

    @staticmethod
    def _update_annotations(task, patch, create_params):
        try:
            return task.update_annotations(patch, create_params=create_params)
        except TypeError:
            try:
                return task.update_annotations(patch, create_params)
            except TypeError:
                if patch:
                    raise RuntimeError("installed CVAT SDK cannot apply annotation deletes safely")
                try:
                    return task.update_annotations(shapes=create_params)
                except TypeError:
                    return task.update_annotations(create_params)

    def restore_state(self, task_id, state):
        task = self._task(task_id)
        attribute_names = self._attribute_names(task)
        saved_by_id = {}
        saved_unidentified = []
        for original in state or []:
            d = self._model_dict(original)
            if d.get("id") is not None:
                saved_by_id[int(d["id"])] = d
            else:
                saved_unidentified.append(d)

        # Only delete harness-owned shapes whose current server content STILL matches
        # what was originally saved. Never delete a shape modified later by a human.
        owned = [s for s in self._annotation_shapes(task) if self._is_harness_shape(s, attribute_names)]
        ids = []
        for current in owned:
            cid = self._get(current, "id")
            if cid is None:
                raise RuntimeError("cannot safely undo CVAT drafts because the server returned shapes without IDs")
            cur_dict = self._model_dict(current)
            saved = saved_by_id.get(int(cid))
            if saved is not None and saved != cur_dict:
                continue  # Human modified this annotation after the agent wrote it; preserve it.
            ids.append(cid)

        # Recreate only saved shapes that are not preserved in-place.
        preserved_ids = {int(self._get(s, "id")) for s in owned if self._get(s, "id") not in ids}
        create_params = []
        try:
            from cvat_sdk import models
            request_cls = models.LabeledShapeRequest
        except (ImportError, AttributeError):
            request_cls = None
        for original in state or []:
            payload = self._model_dict(original)
            oid = payload.pop("id", None)
            if oid is not None and int(oid) in preserved_ids:
                continue
            if request_cls:
                try:
                    create_params.append(request_cls(**payload))
                    continue
                except TypeError as exc:
                    raise RuntimeError("cannot safely reconstruct the saved CVAT shape") from exc
            create_params.append(payload)
        patch = {"deleted_annotation_ids": ids} if ids else {}
        if patch or create_params:
            self._update_annotations(task, patch, create_params)


def build_adapter(spec) -> AnnotationAdapter:
    if spec.backend == "mock":
        return MockCVAT()
    if spec.backend == "sdk":
        def resolve(value):
            if isinstance(value, dict):
                return {k: resolve(v) for k, v in value.items()}
            if isinstance(value, list):
                return [resolve(v) for v in value]
            if isinstance(value, str):
                match = re.fullmatch(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", value)
                if match:
                    name = match.group(1)
                    secret = os.environ.get(name)
                    if not secret:
                        raise ValueError(f"required environment variable {name} is not set")
                    return secret
            return value
        return CvatSdkAdapter(**resolve(spec.params))
    raise KeyError(f"unknown cvat backend {spec.backend!r}")
