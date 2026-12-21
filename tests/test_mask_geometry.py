from __future__ import annotations

import numpy as np
import pytest

from cvat_harness.geometry import (
    box_from_mask,
    decode_mask_points,
    encode_mask_points,
    mask_iou,
    mask_to_polygons,
    polygon_to_mask,
)


def decode_cvat_mask_points(points, image_shape):
    *runs, left, top, right, bottom = points
    width = right - left + 1
    height = bottom - top + 1
    values = []
    foreground = False
    for length in runs:
        values.extend([foreground] * int(length))
        foreground = not foreground
    crop = np.asarray(values, dtype=bool).reshape(height, width)
    output = np.zeros(image_shape, dtype=bool)
    output[top : bottom + 1, left : right + 1] = crop
    return output


def test_encode_mask_points_uses_cvat_rle_and_bbox_suffix():
    mask = np.zeros((8, 10), dtype=bool)
    mask[2:6, 3:8] = True
    encoded = encode_mask_points(mask)

    assert encoded[-4:] == [3, 2, 7, 5]
    assert np.array_equal(decode_cvat_mask_points(encoded, mask.shape), mask)
    assert box_from_mask(mask) == (3, 2, 8, 6)


def test_encode_mask_points_rejects_empty_or_non_2d_masks():
    with pytest.raises(ValueError, match="empty"):
        encode_mask_points(np.zeros((4, 4), dtype=bool))
    with pytest.raises(ValueError, match="2D"):
        encode_mask_points(np.zeros((2, 2, 2), dtype=bool))


def test_mask_to_polygon_and_back_round_trip_when_opencv_is_installed():
    pytest.importorskip("cv2")
    mask = np.zeros((20, 24), dtype=bool)
    mask[3:15, 4:19] = True
    polygons = mask_to_polygons(mask, epsilon_ratio=0.001)
    reconstructed = polygon_to_mask(polygons, mask.shape)
    intersection = np.logical_and(mask, reconstructed).sum()
    union = np.logical_or(mask, reconstructed).sum()
    assert intersection / union > 0.95


def test_polygon_conversion_refuses_holes_instead_of_destroying_topology():
    pytest.importorskip("cv2")
    mask = np.zeros((30, 30), dtype=bool)
    mask[2:28, 2:28] = True
    mask[10:20, 10:20] = False
    with pytest.raises(ValueError, match="holes"):
        mask_to_polygons(mask)


def test_production_cvat_mask_decoder_round_trips_sdk_compatible_rle():
    mask = np.zeros((19, 27), dtype=bool)
    mask[2:14, 4:18] = True
    mask[7:10, 9:13] = False
    encoded = encode_mask_points(mask)

    decoded = decode_mask_points(encoded, mask.shape)
    assert np.array_equal(decoded, mask)
    assert mask_iou(mask, decoded) == 1.0


def test_mask_iou_is_pixel_based_and_rejects_shape_mismatch():
    left = np.zeros((20, 20), dtype=bool)
    right = np.zeros((20, 20), dtype=bool)
    left[1:12, 1:12] = True
    right[7:18, 7:18] = True

    expected = np.logical_and(left, right).sum() / np.logical_or(left, right).sum()
    assert mask_iou(left, right) == pytest.approx(expected)
    with pytest.raises(ValueError, match="identical dimensions"):
        mask_iou(left, np.zeros((10, 10), dtype=bool))
