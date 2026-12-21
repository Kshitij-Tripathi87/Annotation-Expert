from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _eval_boxes(args) -> int:
    from .datasets import load_dut_parquet_slice
    from .evaluation import box_shapes_from_slice, evaluate_boxes, tune_box_thresholds

    slice_data = load_dut_parquet_slice(
        args.parquet,
        max_frames=args.max_frames if args.max_frames > 0 else 10**9,
    )
    raw = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SystemExit("--predictions must be a JSON object: {frame_index: [shape, ...]}")
    preds_by_frame = {int(k): list(v) for k, v in raw.items()}
    gold_by_frame = box_shapes_from_slice(slice_data)
    report: dict = {
        "dataset_id": slice_data.dataset_id,
        "frames": len(slice_data.frames),
        "gold_boxes": sum(len(v) for v in gold_by_frame.values()),
        "metrics": evaluate_boxes(preds_by_frame, gold_by_frame, iou_thr=args.iou_thr),
    }
    if args.thresholds.strip():
        thresholds = [float(t) for t in args.thresholds.split(",") if t.strip()]
        report["sweep"] = tune_box_thresholds(
            preds_by_frame, gold_by_frame, thresholds, iou_thr=args.iou_thr
        )
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="harness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run the synthetic end-to-end demo")
    d.add_argument("--config")
    s = sub.add_parser("serve", help="run the REST service")
    s.add_argument("--config", help="organization YAML (defaults to the bundled example)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    eb = sub.add_parser("eval-boxes", help="score box predictions against a DUT parquet split")
    eb.add_argument("--parquet", required=True, help="parquet shard or split directory")
    eb.add_argument("--predictions", required=True,
                    help="JSON object mapping frame index to [{label, box, confidence?, accepted?}]")
    eb.add_argument("--max-frames", type=int, default=0, help="cap loaded frames (0 = all)")
    eb.add_argument("--iou-thr", type=float, default=0.5)
    eb.add_argument("--thresholds", default="",
                    help="comma-separated confidence thresholds to sweep")
    eb.add_argument("--output", default="", help="optional path to write the JSON report")
    ep = sub.add_parser("eval-pandaset", help="run the reference-free LiDAR tracker on a PandaSet sequence")
    ep.add_argument("--sequence", required=True, help="PandaSet sequence directory")
    ep.add_argument("--labels", default="Car", help="comma-separated cuboid labels to score")
    ep.add_argument("--max-frames", type=int, default=0, help="cap loaded frames (0 = all)")
    ep.add_argument("--range-gate-m", type=float, default=None,
                    help="ego-radius reference range gate in metres (default: detector max_range_m; 'inf' = all)")
    ep.add_argument("--output", default="", help="optional path to write the JSON report")
    a = ap.parse_args(argv)
    if a.cmd == "demo":
        from .demo import run_demo
        run_demo(a.config)
    elif a.cmd == "serve":
        import uvicorn
        if a.config:
            os.environ["HARNESS_CONFIG"] = a.config
        from .api import create_app
        uvicorn.run(create_app(), host=a.host, port=a.port)
    elif a.cmd == "eval-boxes":
        return _eval_boxes(a)
    elif a.cmd == "eval-pandaset":
        from .datasets import run_pandaset_lidar_eval

        labels = [s.strip() for s in a.labels.split(",") if s.strip()]
        report = run_pandaset_lidar_eval(
            a.sequence,
            labels=labels,
            max_frames=a.max_frames if a.max_frames > 0 else None,
            reference_range_m=a.range_gate_m,
        )
        text = json.dumps(report, indent=2, sort_keys=True)
        if a.output:
            Path(a.output).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    return 0


if __name__ == "__main__":
    main()
