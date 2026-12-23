"""Unit tests verifying business metrics math (F1@conf, corner L2 error in orig & 640px space)."""

from __future__ import annotations

import numpy as np

from armor_vision.eval.metrics import ArmorMetricsAccumulator


def test_metrics_exact_tp_fp_fn_and_corner_error():
    acc = ArmorMetricsAccumulator(
        conf_thresholds=(0.25, 0.70), iou_thres=0.5, record_errors_at=0.70
    )

    # Original image GT: 1 armor plate; scale=0.5, pad=(0, 140)
    scale = 0.5
    pad_xy = (0.0, 140.0)
    gt_orig = np.array(
        [[[100.0, 200.0], [100.0, 300.0], [200.0, 300.0], [200.0, 200.0]]], dtype=np.float32
    )
    gt_vis = np.ones((1, 4), dtype=bool)
    gt_cls = np.array([0], dtype=np.int64)
    gt_color = np.array([1], dtype=np.int64)

    # Prediction 1 (conf=0.90): shifted by +2.0 orig px in x (+1.0 input px) -> exact 2.0px orig / 1.0px input error
    pred1_orig = gt_orig[0] + np.array([2.0, 0.0], dtype=np.float32)
    pred1_in = pred1_orig * scale + np.array(pad_xy, dtype=np.float32)

    # Prediction 2 (conf=0.40): false positive at distant location (counts at 0.25, filtered out at 0.70)
    pred2_in = np.array(
        [[500.0, 500.0], [500.0, 540.0], [540.0, 540.0], [540.0, 500.0]], dtype=np.float32
    )

    rows = np.array(
        [
            [*pred1_in.reshape(-1), 0.0, 1.0, 0.90],
            [*pred2_in.reshape(-1), 1.0, 0.0, 0.40],
        ],
        dtype=np.float32,
    )

    acc.update(
        rows, gt_orig, gt_vis, gt_cls, gt_color, scale=scale, pad_xy=pad_xy, image_path="fake.png"
    )
    res = acc.compute()

    # At conf=0.70: 1 TP, 0 FP, 0 FN
    m70 = res[0.70]
    assert (m70.tp, m70.fp, m70.fn) == (1, 0, 0)
    assert np.isclose(m70.f1, 1.0)
    assert np.isclose(m70.cls_acc, 1.0)
    assert np.isclose(m70.color_acc, 1.0)
    assert np.isclose(m70.corner_mean_orig_px, 2.0, atol=1e-4)
    assert np.isclose(m70.corner_mean_640_px, 1.0, atol=1e-4)

    # At conf=0.25: 1 TP, 1 FP, 0 FN -> P=0.5, R=1.0
    m25 = res[0.25]
    assert (m25.tp, m25.fp, m25.fn) == (1, 1, 0)
    assert np.isclose(m25.precision, 0.5)
    assert np.isclose(m25.recall, 1.0)
