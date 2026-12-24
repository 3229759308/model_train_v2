"""Shared numerical parity assertions for exported detection tensors."""

from __future__ import annotations

import numpy as np


def assert_detections_allclose(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    atol: float = 1e-3,
    rtol: float = 1e-3,
) -> None:
    """Assert `[1, K, 11]` detection parity while tolerating Top-K rank swaps on near-tied scores.

    Cross-runtime FP32 rounding (~1e-5) between PyTorch, ONNX Runtime, and OpenVINO across
    different CPU SIMD architectures can swap adjacent Top-K rows whose confidence scores differ
    by less than `atol`. Any row permutation is permitted ONLY as a 1-to-1 bijection between rows
    whose confidence scores agree within `max(2 * atol, 1e-4)`, and all 11 columns of every
    matched row must still satisfy `np.testing.assert_allclose(..., atol=atol, rtol=rtol)`.
    """
    assert actual.shape == expected.shape, f"Shape mismatch: {actual.shape} vs {expected.shape}"
    assert actual.ndim == 3 and actual.shape[0] == 1 and actual.shape[2] == 11, (
        f"Expected [1, K, 11] detection tensor, got {actual.shape}"
    )

    a = actual[0]
    e = expected[0]
    k = a.shape[0]
    score_tie_tol = max(2.0 * atol, 1e-4)

    aligned = np.empty_like(a)
    matched_expected = np.zeros(k, dtype=bool)
    used_actual = np.zeros(k, dtype=bool)

    # Pass 1: lock in exact-rank matches
    for i in range(k):
        if np.allclose(a[i], e[i], atol=atol, rtol=rtol):
            aligned[i] = a[i]
            matched_expected[i] = True
            used_actual[i] = True

    # Pass 2: match remaining rows 1-to-1 only among near-tied confidence scores
    for i in range(k):
        if matched_expected[i]:
            continue
        best_j = -1
        best_err = float("inf")
        for j in range(k):
            if used_actual[j]:
                continue
            if (
                abs(float(e[j, 10]) - float(e[i, 10])) > score_tie_tol
                or abs(float(a[j, 10]) - float(e[i, 10])) > score_tie_tol
            ):
                continue
            err = float(np.max(np.abs(a[j] - e[i])))
            if err < best_err:
                best_err = err
                best_j = j
        if best_j >= 0:
            aligned[i] = a[best_j]
            used_actual[best_j] = True
            matched_expected[i] = True
        else:
            # Guaranteed to fail assert_allclose below (Pass 1 already confirmed mismatch)
            aligned[i] = a[i]

    np.testing.assert_allclose(aligned, e, atol=atol, rtol=rtol)
