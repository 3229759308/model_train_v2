"""Unit tests asserting geometric consistency of horizontal flip, affine, and letterbox transforms."""

from __future__ import annotations

import numpy as np

from armor_vision.data.transforms import (
    apply_horizontal_flip,
    apply_random_affine,
    letterbox_image,
)


def test_horizontal_flip_reorders_corners_and_aligns_bbox():
    h, w = 240, 320
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Distinct asymmetric armor quad in LT, LB, RB, RT order
    kpts = np.array(
        [[[40.0, 50.0], [45.0, 120.0], [115.0, 118.0], [110.0, 48.0]]],
        dtype=np.float32,
    )
    vis = np.array([[True, True, False, True]], dtype=bool)
    boxes = np.array([[40.0, 48.0, 115.0, 120.0]], dtype=np.float32)

    # Paint unique RGB markers at each original corner (pixel index = int(x), int(y))
    marker_colors = [
        (10, 20, 200),  # LT
        (20, 200, 10),  # LB
        (200, 20, 10),  # RB
        (200, 200, 10),  # RT
    ]
    for (x, y), col in zip(kpts[0], marker_colors, strict=True):
        img[int(y), int(x)] = col

    flip_img, flip_boxes, flip_kpts, flip_vis = apply_horizontal_flip(img, boxes, kpts, vis)

    # LT <-> RT (0 <-> 3), LB <-> RB (1 <-> 2)
    expected_kpts = np.array(
        [
            [
                [w - 110.0, 48.0],  # new LT was old RT
                [w - 115.0, 118.0],  # new LB was old RB
                [w - 45.0, 120.0],  # new RB was old LB
                [w - 40.0, 50.0],  # new RT was old LT
            ]
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(flip_kpts, expected_kpts, atol=1e-5)

    # Visibility must follow the exact same permutation [3, 2, 1, 0]
    expected_vis = np.array([[True, False, True, True]], dtype=bool)
    np.testing.assert_array_equal(flip_vis, expected_vis)

    # Flipped bbox must tightly match flipped keypoints
    derived_box = np.concatenate([flip_kpts[0].min(axis=0), flip_kpts[0].max(axis=0)])
    np.testing.assert_allclose(flip_boxes[0], derived_box, atol=1e-5)

    # Double flip must recover original image, boxes, corners, and visibility identically
    img2, boxes2, kpts2, vis2 = apply_horizontal_flip(flip_img, flip_boxes, flip_kpts, flip_vis)
    np.testing.assert_array_equal(img2, img)
    np.testing.assert_allclose(boxes2, boxes, atol=1e-5)
    np.testing.assert_allclose(kpts2, kpts, atol=1e-5)
    np.testing.assert_array_equal(vis2, vis)


def test_letterbox_round_trip_coordinates():
    img = np.full((720, 1280, 3), 50, dtype=np.uint8)
    canvas, meta = letterbox_image(img, input_size=(640, 640))
    assert canvas.shape == (640, 640, 3)
    assert meta.scale == 640.0 / 1280.0
    assert meta.pad_left == 0
    assert meta.pad_top == (640 - 360) // 2

    pts = np.array([[100.5, 220.25], [900.0, 650.75]], dtype=np.float32)
    in_pts = meta.orig_to_input_points(pts)
    recovered = meta.input_to_orig_points(in_pts)
    np.testing.assert_allclose(recovered, pts, atol=1e-4)


def test_affine_marks_oob_corners_invisible():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    # Place an armor right near the left edge and translate left so LT/LB leave [0, 100]
    kpts = np.array([[[2.0, 40.0], [2.0, 70.0], [40.0, 70.0], [40.0, 40.0]]], dtype=np.float32)
    boxes = np.array([[2.0, 40.0, 40.0, 70.0]], dtype=np.float32)
    vis = np.ones((1, 4), dtype=bool)
    cls_ids = np.array([0], dtype=np.int64)
    col_ids = np.array([1], dtype=np.int64)

    class _FixedRng:
        def uniform(self, low, high):
            if low == high:
                return low
            # Force negative x translation (-0.1 * 100 = -10px)
            return low

    _, new_boxes, new_kpts, new_vis, _, _ = apply_random_affine(
        img,
        boxes,
        kpts,
        vis,
        cls_ids,
        col_ids,
        scale_range=(1.0, 1.0),
        translate_frac=0.1,
        degrees=0.0,
        min_box_size=4.0,
        rng=_FixedRng(),  # type: ignore[arg-type]
    )
    assert len(new_boxes) == 1
    assert not new_vis[0, 0] and not new_vis[0, 1]  # LT & LB shifted to x=-8 < 0
    assert new_vis[0, 2] and new_vis[0, 3]  # RB & RT remain inside [0, 100]
    assert new_boxes[0, 0] >= 0.0 and new_boxes[0, 2] <= 100.0
