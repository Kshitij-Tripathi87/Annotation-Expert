"""Tests for defense multi-sensor dataset catalog, CVAT converters, and safety validators."""
from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cvat_harness.datasets import (
    DATASET_CATALOG,
    LicensePolicyError,
    LicenseTier,
    TaskKind,
    assert_homogeneous_task_media,
    assert_license_allowed,
    build_2d_contextual_zip,
    build_3d_option2_zip,
    build_jsonl_manifest,
    export_cvat_xml_1_1,
    export_generic_tsv_audio,
    inspect_and_normalize_thermal,
    load_anti_uav_sequence,
    load_coco_slice,
    load_cvat_xml_1_1,
    load_dut_parquet_slice,
    load_voc_slice,
    load_yolo_slice,
    validate_3d_archive_sidecars,
    validate_and_normalize_pcd,
    validate_cvat_backup_zip,
)


def _save_gray_u8(path: Path, w: int = 80, h: int = 64) -> None:
    arr = np.full((h, w), 90, dtype=np.uint8)
    arr[20:40, 30:55] = 220
    Image.fromarray(arr).save(path)


def test_license_segregation_and_catalog_metadata():
    assert DATASET_CATALOG["hit_uav"].license_tier == LicenseTier.PERMISSIVE_COMMERCIAL
    assert DATASET_CATALOG["simuletic_swarm"].license_tier == LicenseTier.PERMISSIVE_COMMERCIAL
    assert DATASET_CATALOG["itu_acoustic_drone"].license_tier == LicenseTier.PERMISSIVE_COMMERCIAL
    assert DATASET_CATALOG["nuscenes_mini"].license_tier == LicenseTier.NON_COMMERCIAL_EVAL
    assert DATASET_CATALOG["simuletic_tank"].license_tier == LicenseTier.NON_COMMERCIAL_EVAL
    assert DATASET_CATALOG["lasher"].has_regional_download_friction is True
    assert DATASET_CATALOG["anti_uav"].low_light_enhance_default is False

    assert_license_allowed(LicenseTier.PERMISSIVE_COMMERCIAL, commercial_target=True)
    with pytest.raises(LicensePolicyError):
        assert_license_allowed(LicenseTier.NON_COMMERCIAL_EVAL, commercial_target=True)
    with pytest.raises(LicensePolicyError):
        assert_license_allowed(LicenseTier.RESEARCH_VERIFY, commercial_target=True)


def test_strict_2d_3d_audio_task_separation():
    assert assert_homogeneous_task_media(["a.jpg", "b.png"], TaskKind.IMAGE_2D) == TaskKind.IMAGE_2D
    assert assert_homogeneous_task_media(["0001.pcd"], TaskKind.LIDAR_3D) == TaskKind.LIDAR_3D
    assert assert_homogeneous_task_media(["clip.wav"], TaskKind.AUDIO_1D) == TaskKind.AUDIO_1D
    with pytest.raises(ValueError, match="prohibits mixing"):
        assert_homogeneous_task_media(["a.jpg", "0001.pcd"])


def test_thermal_14bit_agc_detection_and_rgb_passthrough():
    raw_14 = np.full((40, 60), 2000, dtype=np.uint16)
    raw_14[10:25, 20:40] = 12000
    ir_info = inspect_and_normalize_thermal(raw_14)
    assert ir_info.bit_depth == 14
    assert ir_info.needs_agc is True
    assert ir_info.is_thermal_like is True
    assert ir_info.normalized_u8.dtype == np.uint8
    assert ir_info.normalized_u8.shape == (40, 60, 3)
    assert int(ir_info.normalized_u8.max()) == 255

    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    rgb[..., 0] = 200
    rgb[..., 2] = 40
    rgb_info = inspect_and_normalize_thermal(rgb)
    assert rgb_info.needs_agc is False
    assert rgb_info.is_thermal_like is False


def test_pcd_sanitizer_normalizes_doubles_ascii_intensity_and_nans(tmp_path: Path):
    ascii_bad = (
        "# .PCD v0.7\n"
        "VERSION 0.7\n"
        "FIELDS x y z intensity rgb\n"
        "SIZE 8 8 8 4 4\n"
        "TYPE F F F F U\n"
        "COUNT 1 1 1 1 1\n"
        "WIDTH 3\n"
        "HEIGHT 1\n"
        "POINTS 3\n"
        "DATA ascii\n"
        "1.0 2.0 3.0 127.5 16711680\n"
        "nan 0.0 1.0 255.0 65280\n"
        "4.0 5.0 6.0 255.0 255\n"
    ).encode("ascii")
    cleaned, report = validate_and_normalize_pcd(ascii_bad, output_path=tmp_path / "clean.pcd")
    assert report["input_points"] == 3
    assert report["output_points"] == 2
    assert report["dropped_non_finite"] == 1
    assert "normalized_float64_to_float32" in report["issues_fixed"]
    assert "converted_ascii_to_binary" in report["issues_fixed"]
    assert "dropped_ascii_color_field" in report["issues_fixed"]
    assert "scaled_intensity_to_unit_range" in report["issues_fixed"]
    assert b"SIZE 4 4 4 4\n" in cleaned
    assert b"DATA binary\n" in cleaned


def test_3d_option2_zip_and_sidecar_invertibility_check(tmp_path: Path):
    pcd = tmp_path / "0001.pcd"
    pcd.write_text(
        "VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA ascii\n1 2 3\n",
        encoding="utf-8",
    )
    img = tmp_path / "cam0.png"
    _save_gray_u8(img)
    good_k = [[500.0, 0.0, 40.0], [0.0, 500.0, 32.0], [0.0, 0.0, 1.0]]
    good_e = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    out_zip = tmp_path / "scene3d.zip"
    _, reports = build_3d_option2_zip(
        [{"stem": "0001", "pcd": pcd, "contexts": [{"image": img, "intrinsic_matrix": good_k, "extrinsic_matrix": good_e}]}],
        out_zip,
    )
    assert len(reports) == 1
    extract_dir = tmp_path / "ext"
    with zipfile.ZipFile(out_zip) as zf:
        zf.extractall(extract_dir)
    assert validate_3d_archive_sidecars(extract_dir) == []

    # Singular intrinsic matrix must be rejected.
    bad_k = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    with pytest.raises(ValueError, match="invertible"):
        build_3d_option2_zip(
            [{"stem": "0001", "pcd": pcd, "contexts": [{"image": img, "intrinsic_matrix": bad_k, "extrinsic_matrix": good_e}]}],
            tmp_path / "bad.zip",
        )


def test_coco_obb_voc_yolo_anti_uav_cvat_xml_tsv_and_manifests(tmp_path: Path):
    img = tmp_path / "0001.png"
    _save_gray_u8(img, 100, 80)

    # 1. COCO (HBB + rotated OBB + DontCare filtered)
    coco_json = tmp_path / "coco.json"
    coco_json.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "0001.png", "width": 100, "height": 80}],
                "categories": [{"id": 1, "name": "car"}, {"id": 2, "name": "DontCare"}],
                "annotations": [
                    {"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 12, 30, 20]},
                    {"id": 11, "image_id": 1, "category_id": 1, "bbox": [50, 40, 20, 10, math.pi / 4]},
                    {"id": 12, "image_id": 1, "category_id": 2, "bbox": [0, 0, 10, 10]},
                ],
            }
        ),
        encoding="utf-8",
    )
    coco_slice = load_coco_slice(coco_json, tmp_path)
    assert coco_slice.frames[0].modality_hint == "thermal_ir"
    assert len(coco_slice.frames[0].annotations) == 2
    assert coco_slice.frames[0].annotations[1].shape_type == "polygon"
    xml = export_cvat_xml_1_1(coco_slice)
    parsed = load_cvat_xml_1_1(xml)
    assert parsed["version"] == "1.1"
    assert len(parsed["images"][0]["shapes"]) == 2

    # 2. Pascal VOC XML
    voc_dir = tmp_path / "voc"
    voc_dir.mkdir()
    (voc_dir / "0001.xml").write_text(
        "<annotation><filename>0001.png</filename><object><name>person</name>"
        "<bndbox><xmin>5</xmin><ymin>6</ymin><xmax>25</xmax><ymax>36</ymax></bndbox></object>"
        "<object><name>DontCare</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>5</xmax><ymax>5</ymax></bndbox></object></annotation>",
        encoding="utf-8",
    )
    voc_slice = load_voc_slice(voc_dir, tmp_path)
    assert voc_slice.labels == ["person"]
    assert len(voc_slice.frames[0].annotations) == 1

    # 3. YOLO
    yolo_dir = tmp_path / "yolo"
    (yolo_dir / "images").mkdir(parents=True)
    (yolo_dir / "labels").mkdir()
    _save_gray_u8(yolo_dir / "images" / "uav0.png", 100, 100)
    (yolo_dir / "data.yaml").write_text("names: [tank, drone, soldier, people]\n", encoding="utf-8")
    (yolo_dir / "labels" / "uav0.txt").write_text("1 0.5 0.5 0.2 0.1\n", encoding="utf-8")
    yolo_slice = load_yolo_slice(yolo_dir)
    assert yolo_slice.frames[0].annotations[0].label == "drone"
    assert yolo_slice.frames[0].annotations[0].points == [40.0, 45.0, 60.0, 55.0]

    # 4. Anti-UAV sequence (exist=0 preserved)
    seq_dir = tmp_path / "anti"
    seq_dir.mkdir()
    _save_gray_u8(seq_dir / "0001.png", 100, 80)
    _save_gray_u8(seq_dir / "0002.png", 100, 80)
    (seq_dir / "IR_label.json").write_text(
        json.dumps({"exist": [1, 0], "gt_rect": [[10, 15, 20, 10], [0, 0, 0, 0]]}),
        encoding="utf-8",
    )
    anti = load_anti_uav_sequence(seq_dir)
    assert anti.frames[0].present is True and len(anti.frames[0].annotations) == 1
    assert anti.frames[1].present is False and len(anti.frames[1].annotations) == 0
    vxml = export_cvat_xml_1_1(anti)
    vparsed = load_cvat_xml_1_1(vxml)
    assert len(vparsed["tracks"]) == 1

    # 5. 2D contextual related_images zip, Generic TSV audio, JSONL manifest, Backup zip check
    ctx_img = tmp_path / "rgb_ctx.png"
    _save_gray_u8(ctx_img)
    ctx_zip = build_2d_contextual_zip([(img, [ctx_img])], tmp_path / "paired.zip")
    with zipfile.ZipFile(ctx_zip) as zf:
        assert "related_images/0001.png/rgb_ctx.png" in zf.namelist()
    tsv = export_generic_tsv_audio([{"start": 0.0, "end": 1.5, "label": "drone"}])
    assert "0.000\t1.500\tdrone" in tsv
    mfile = build_jsonl_manifest(
        media_type="images",
        items=[{"name": "0001", "extension": ".png", "width": 100, "height": 80}],
        output_path=tmp_path / "manifest.jsonl",
    )
    assert mfile.read_text(encoding="utf-8").splitlines()[0] == '{"version": "1.1"}'

    bzip = tmp_path / "backup.zip"
    with zipfile.ZipFile(bzip, "w") as zf:
        zf.writestr("project.json", json.dumps({"name": "tier1-smoke"}))
        zf.writestr("task_1/task.json", json.dumps({"name": "hit-uav"}))
        zf.writestr("task_1/annotations.json", json.dumps([]))
        zf.writestr("task_1/data/0001.png", img.read_bytes())
    summary = validate_cvat_backup_zip(bzip)
    assert summary == {"kind": "project", "name": "tier1-smoke", "task_count": 1, "lightweight": False}


def test_probe_image_fast_path_matches_thermal_inspection(tmp_path: Path):
    from cvat_harness.datasets.converters import _probe_image
    from cvat_harness.datasets.validators import inspect_and_normalize_thermal

    gray = np.full((32, 48), 90, dtype=np.uint8)
    gray[10:20, 10:20] = 200
    rgb = np.zeros((32, 48, 3), dtype=np.uint8)
    rgb[..., 0] = 200
    rgb[..., 2] = 40
    near_gray = np.full((16, 16, 3), 100, dtype=np.uint8)
    near_gray[..., 0] = 101  # chroma 1 < 2.0 => still gray-like
    u14 = np.full((32, 48), 2000, dtype=np.uint16)
    u14[5:10, 5:10] = 12000
    u16 = np.full((32, 48), 40000, dtype=np.uint16)

    cases = {"gray_u8": gray, "rgb_u8": rgb, "near_gray_u8": near_gray, "uint16_14": u14, "uint16_16": u16}
    for name, arr in cases.items():
        path = tmp_path / f"{name}.png"
        Image.fromarray(arr).save(path)
        reloaded = np.asarray(Image.open(path))
        info = inspect_and_normalize_thermal(reloaded)
        expected = (
            int(reloaded.shape[1]),
            int(reloaded.shape[0]),
            "thermal_ir" if info.is_thermal_like else "rgb",
            info.bit_depth,
            info.needs_agc,
        )
        assert _probe_image(path) == expected, name

    # JPEG draft fast path keeps original dimensions and color/grayscale classification.
    color_jpg = tmp_path / "color.jpg"
    Image.fromarray(rgb).save(color_jpg)
    plain_jpg = tmp_path / "plain.jpg"
    Image.fromarray(gray).save(plain_jpg)
    assert _probe_image(color_jpg) == (48, 32, "rgb", 8, False)
    assert _probe_image(plain_jpg) == (48, 32, "thermal_ir", 8, False)


def _jpeg_bytes(rgb_value: int = 120, w: int = 100, h: int = 80) -> bytes:
    arr = np.full((h, w, 3), rgb_value, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def _write_dut_shard(path: Path, rows: list[dict]) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    image_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    table = pa.table(
        {
            "image_id": [r["image_id"] for r in rows],
            "image": pa.array(
                [{"bytes": r["bytes"], "path": r.get("path", f"{r['image_id']}.jpg")} for r in rows],
                type=image_type,
            ),
            "width": [r.get("width", 100) for r in rows],
            "height": [r.get("height", 80) for r in rows],
            "objects": [r["objects"] for r in rows],
        }
    )
    pq.write_table(table, path)


def test_dut_parquet_loader_materializes_frames_boxes_and_keeps_splits_apart(tmp_path: Path):
    pytest.importorskip("pyarrow")
    val_bytes = _jpeg_bytes(120)
    test_bytes = _jpeg_bytes(200)
    shard_rows = [
        {
            "image_id": "00001",
            "bytes": val_bytes,
            "objects": repr({"bbox": [[10.0, 12.0, 50.0, 40.0], [90.0, 70.0, 130.0, 90.0]], "category": [0, 0]}),
        },
        {
            "image_id": "00002",
            "bytes": _jpeg_bytes(60),
            "objects": repr({"bbox": [[5.0, 5.0, 25.0, 25.0]], "category": [7]}),
        },
        {"image_id": "00003", "bytes": _jpeg_bytes(30), "objects": ""},
    ]
    val_shard = tmp_path / "detection-parquet" / "val" / "val-00000.parquet"
    _write_dut_shard(val_shard, shard_rows)

    loaded = load_dut_parquet_slice(val_shard, max_frames=10)
    assert [f.index for f in loaded.frames] == [0, 1, 2]
    assert loaded.frames[0].width == 100 and loaded.frames[0].height == 80
    assert loaded.frames[0].sha256 == hashlib.sha256(val_bytes).hexdigest()
    # Box 2 extends past the right/bottom edge and must be clipped to frame bounds.
    assert [a.points for a in loaded.frames[0].annotations] == [[10.0, 12.0, 50.0, 40.0], [90.0, 70.0, 100.0, 80.0]]
    assert all(a.label == "drone" for a in loaded.frames[0].annotations)
    # Unknown category id falls back to class_<id>; empty objects row stays annotation-free.
    assert loaded.frames[1].annotations[0].label == "class_7"
    assert loaded.frames[2].annotations == []
    assert loaded.labels == ["drone", "class_7"]
    assert loaded.task_kind == TaskKind.IMAGE_2D

    parsed = load_cvat_xml_1_1(export_cvat_xml_1_1(loaded))
    assert len(parsed["images"]) == 3
    assert len(parsed["images"][0]["shapes"]) == 2

    # max_frames bounds the result and re-runs are idempotent.
    capped = load_dut_parquet_slice(val_shard, max_frames=1)
    assert len(capped.frames) == 1
    again = load_dut_parquet_slice(val_shard, max_frames=10)
    assert [f.sha256 for f in again.frames] == [f.sha256 for f in loaded.frames]

    # val and test reuse image IDs: loading the parent directory must not overwrite frames.
    _write_dut_shard(
        tmp_path / "detection-parquet" / "test" / "test-00000.parquet",
        [{"image_id": "00001", "bytes": test_bytes, "objects": repr({"bbox": [[1.0, 1.0, 20.0, 20.0]], "category": [0]})}],
    )
    both = load_dut_parquet_slice(tmp_path / "detection-parquet", max_frames=10)
    by_sha = {f.sha256 for f in both.frames}
    assert hashlib.sha256(test_bytes).hexdigest() in by_sha
    assert hashlib.sha256(val_bytes).hexdigest() in by_sha
    assert len({f.path for f in both.frames}) == len(both.frames)
    assert (tmp_path / "detection-parquet" / "val" / "frames" / "00001.jpg").read_bytes() == val_bytes
    assert (tmp_path / "detection-parquet" / "test" / "frames" / "00001.jpg").read_bytes() == test_bytes
