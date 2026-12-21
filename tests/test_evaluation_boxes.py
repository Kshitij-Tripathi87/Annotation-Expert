"""Tests for box-only gold scoring (DUT Anti-UAV style) and threshold tuning."""
from __future__ import annotations

import json
import numpy as np
import pytest
from PIL import Image

from cvat_harness.evaluation import (
    box_shapes_from_slice,
    evaluate_boxes,
    gate,
    tune_box_thresholds,
)


def test_evaluate_boxes_scores_tp_fp_fn_and_ignores_masks():
    gold = {
        0: [{"label": "drone", "box": [10, 10, 50, 50]}, {"label": "drone", "box": [100, 100, 140, 140]}],
        1: [{"label": "drone", "box": [0, 0, 30, 30]}],
    }
    preds = {
        0: [
            {"label": "drone", "box": [10, 10, 50, 50], "accepted": True},
            {"label": "drone", "box": [200, 200, 240, 240]},
        ],
        1: [{"label": "drone", "box": [0, 0, 30, 30], "accepted": False}],
    }
    m = evaluate_boxes(preds, gold, iou_thr=0.5)
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["mean_box_iou"] == pytest.approx(1.0)
    assert m["class_accuracy"] == pytest.approx(1.0)
    assert m["auto_accept_precision"] == pytest.approx(1.0)
    assert m["per_class"]["drone"]["precision"] == pytest.approx(2 / 3)
    assert m["per_class"]["drone"]["recall"] == pytest.approx(2 / 3)


def test_evaluate_boxes_matches_greedy_iou_and_counts_label_mismatch_as_fp_fn():
    gold = {0: [{"label": "drone", "box": [0, 0, 40, 40]}]}
    # Label mismatch: matched geometrically but counts as FP + FN, like mask evaluate().
    m = evaluate_boxes({0: [{"label": "bird", "box": [0, 0, 40, 40]}]}, gold)
    assert (m["tp"], m["fp"], m["fn"]) == (0, 1, 1)
    assert m["class_accuracy"] == pytest.approx(0.0)
    # IoU 0.25 is below 0.5 threshold; a shifted box with IoU 0.6 passes.
    low = evaluate_boxes({0: [{"label": "drone", "box": [20, 0, 60, 40]}]}, gold)
    assert (low["tp"], low["mean_box_iou"]) == (0, 0.0)
    high = evaluate_boxes({0: [{"label": "drone", "box": [10, 0, 50, 40]}]}, gold)
    assert high["tp"] == 1 and high["mean_box_iou"] == pytest.approx(0.6)
    # Empty predictions still score all gold boxes as false negatives.
    empty = evaluate_boxes({}, gold)
    assert (empty["precision"], empty["recall"], empty["fn"]) == (0.0, 0.0, 1)
    assert "auto_accept_precision" not in empty


def test_gate_detects_box_metric_regression():
    base = {"precision": 0.9, "recall": 0.9, "mean_box_iou": 0.8}
    assert not gate({"precision": 0.9, "recall": 0.9, "mean_box_iou": 0.7}, base).passed
    assert gate({"precision": 0.9, "recall": 0.9, "mean_box_iou": 0.795}, base).passed


def test_tune_box_thresholds_picks_best_f1_and_keeps_unscored_predictions():
    gold = {
        0: [{"label": "drone", "box": [0, 0, 20, 20]}],
        1: [{"label": "drone", "box": [0, 0, 20, 20]}],
    }
    preds = {
        0: [
            {"label": "drone", "box": [0, 0, 20, 20], "confidence": 0.9},
            {"label": "drone", "box": [50, 50, 70, 70], "confidence": 0.2},
        ],
        1: [{"label": "drone", "box": [0, 0, 20, 20], "confidence": 0.4}],
    }
    tune = tune_box_thresholds(preds, gold, [0.1, 0.3, 0.5, 0.95])
    by_thr = {r["threshold"]: r for r in tune["results"]}
    assert by_thr[0.1]["tp"] == 2 and by_thr[0.1]["fp"] == 1
    assert by_thr[0.5]["tp"] == 1 and by_thr[0.5]["fn"] == 1
    assert by_thr[0.95]["tp"] == 0
    assert tune["best_threshold"] == pytest.approx(0.3)
    assert tune["best_f1"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        tune_box_thresholds(preds, gold, [])

    # Predictions without a confidence value are kept at every threshold.
    no_conf = {0: [{"label": "drone", "box": [0, 0, 20, 20]}]}
    swept = tune_box_thresholds(no_conf, {0: gold[0]}, [0.5, 0.99])
    assert all(r["tp"] == 1 for r in swept["results"])


def test_box_shapes_from_slice_extracts_rectangles_only(tmp_path):
    from cvat_harness.datasets import DatasetAnnotation, DatasetFrame, DatasetSlice, LicenseTier, TaskKind

    frames = [
        DatasetFrame(
            index=0,
            path=tmp_path / "0.jpg",
            width=64,
            height=48,
            sha256="x",
            annotations=[
                DatasetAnnotation("drone", "rectangle", [1, 2, 30, 40]),
                DatasetAnnotation("drone", "polygon", [0, 0, 5, 0, 5, 5]),
            ],
        ),
        DatasetFrame(index=1, path=tmp_path / "1.jpg", width=64, height=48, sha256="y", annotations=[]),
    ]
    sl = DatasetSlice("dut_anti_uav", TaskKind.IMAGE_2D, LicenseTier.PERMISSIVE_COMMERCIAL, ["drone"], frames)
    gold = box_shapes_from_slice(sl)
    assert gold == {0: [{"label": "drone", "box": [1.0, 2.0, 30.0, 40.0]}], 1: []}


def test_cli_eval_boxes_scores_synthetic_parquet(tmp_path, capsys):
    pytest.importorskip("pyarrow")
    import pyarrow as pa
    import pyarrow.parquet as pq

    img_path = tmp_path / "src.png"
    Image.new("RGB", (100, 80), (120, 130, 140)).save(img_path)
    payload = img_path.read_bytes()
    image_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    shard = tmp_path / "val-00000.parquet"
    table = pa.table(
        {
            "image_id": ["00001", "00002"],
            "image": pa.array(
                [{"bytes": payload, "path": "00001.png"}, {"bytes": payload, "path": "00002.png"}],
                type=image_type,
            ),
            "width": [100, 100],
            "height": [80, 80],
            "objects": [
                repr({"bbox": [[10.0, 10.0, 30.0, 30.0]], "category": [0]}),
                repr({"bbox": [[50.0, 50.0, 80.0, 70.0]], "category": [0]}),
            ],
        }
    )
    pq.write_table(table, shard)
    preds = {
        "0": [
            {"label": "drone", "box": [10, 10, 30, 30], "confidence": 0.9},
            {"label": "drone", "box": [60, 10, 80, 30], "confidence": 0.2},
        ],
        "1": [{"label": "drone", "box": [50, 50, 80, 70], "confidence": 0.6}],
    }
    pred_path = tmp_path / "preds.json"
    pred_path.write_text(json.dumps(preds), encoding="utf-8")
    out_path = tmp_path / "report.json"

    from cvat_harness.cli import main

    rc = main([
        "eval-boxes",
        "--parquet", str(shard),
        "--predictions", str(pred_path),
        "--thresholds", "0.1,0.5",
        "--output", str(out_path),
    ])
    assert rc == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["frames"] == 2 and report["gold_boxes"] == 2
    assert report["metrics"]["tp"] == 2 and report["metrics"]["fp"] == 1
    assert report["sweep"]["best_threshold"] == pytest.approx(0.5)
    printed = json.loads(capsys.readouterr().out)
    assert printed["metrics"]["recall"] == pytest.approx(1.0)
