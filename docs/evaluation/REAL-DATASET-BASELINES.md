# Real-dataset evaluation baselines

These checks validate the dataset loaders and scoring paths on real downloaded data. They are
not model-quality leaderboards: the DUT run is a gold-vs-gold and empty-prediction harness
smoke, and the PandaSet run is a reference-free heuristic detector/tracker baseline.

## DUT Anti-UAV parquet (`eval-boxes`)

Split: `detection-parquet/val` (3 shards, 2,600 frames, 2,620 `drone` boxes). Image bytes are
materialized per-shard by `load_dut_parquet_slice`; only box rectangles are scored.

| Predictions | Frames | Gold boxes | Precision | Recall | F1 | Mean box IoU |
|---|---|---|---|---|---|---|
| Copy of gold boxes (`confidence=1.0`) | 2,600 | 2,620 | 1.0 | 1.0 | 1.0 | 1.0 |
| Empty `{}` | 2,600 | 2,620 | 0.0 | 0.0 | 0.0 | 0.0 (2620 FN) |

Threshold sweep at `0.1, 0.5, 0.9` returns the same perfect operating point for the gold copy
(best threshold 0.1, tie broken toward lower threshold). These results confirm parquet
loading, rectangle extraction, IoU matching, mismatch accounting, and the CLI/report path.

Reproduce (after downloading the DUT parquet split under `eval_data/fresh_set/dut_parquet/`):

```bash
python -m cvat_harness.cli eval-boxes \
  --parquet eval_data/fresh_set/dut_parquet/detection-parquet/val \
  --predictions gold_preds.json --thresholds 0.1,0.5,0.9 --output report.json
```

## PandaSet sequence 011 (`eval-pandaset`)

Sequence: 80 frames at 10 Hz (`dt=0.1 s`), 360-degree LiDAR plus persistent UUID cuboids.
PandaSet ships GPS fixes rather than per-frame sensor poses, so the loader builds
translation-only ENU poses anchored at frame 0. Lidar points and cuboid centres share the
same world frame; cuboid `sensor_id` is annotation provenance and is not filtered.

Protocol: score `Car` cuboids whose horizontal centre is within 55 m of the GPS-derived ego
sensor position (the detector's default `max_range_m`). This gates out 6,352 of 8,222
annotated car boxes that lie outside the detector's operating range rather than counting them
as misses. Ground-truth cuboids are used only by the post-hoc scorer; the detector and tracker
are reference-free.

| Signal | Value |
|---|---|
| Frames | 80 |
| Reference boxes scored (within 55 m) | 1,870 (of 8,222 annotated) |
| Raw LiDAR detections | 864 (~10.8/frame) |
| Confirmed tracks | 43 |
| TP / FP / FN | 816 / 843 / 1,054 |
| Precision | 0.4919 |
| Recall | 0.4364 |
| IDF1 | 0.4120 |
| ID switches | 0 |
| Mean centre error (matched) | 0.507 m |
| Detection compute | 242.06 s (~3.03 s/frame, single process) |
| Tracking compute | 0.13 s |

The baseline confirms 43 tracks, with the scorer's top-12 matched reference/prediction pairs
reporting 0 ID switches and 0 post-exit phantom frames. Precision/recall are modest: the 55 m
reference set averages ~23 cars/frame while the clustering detector emits ~11 raw
detections/frame and tracker coasting adds predicted frames. Next steps to improve the score:
faster/cleaner ground + Euclidean clustering, detections for distant/occluded vehicles, and
tighter occlusion coasting. The 3 s/frame detector is the current bottleneck and should be
optimized before wide sweeps.

Reproduce (after extracting sequence 011 under `eval_data/fresh_set/pandaset/`):

```bash
python -m cvat_harness.cli eval-pandaset \
  --sequence eval_data/fresh_set/pandaset/011 \
  --labels Car --range-gate-m 55 \
  --output pandaset_011_report.json
```

## Test coverage

- `tests/test_evaluation_boxes.py`: box matching, label mismatch, IoU threshold, gate
  regression, threshold sweep, parquet CLI round-trip.
- `tests/datasets/test_pandaset_loader.py`: GPS ENU poses, cuboid dimension mapping and
  `sensor_id` handling, range-gated references, track scoring, end-to-end synthetic
  detection/tracking, CLI report.

Run the optional-extra tests with `pandas`/`pyarrow` installed
(`pip install -e ".[parquet,pandaset]"`):

```bash
python -m pytest tests/datasets tests/test_evaluation_boxes.py -q
```
