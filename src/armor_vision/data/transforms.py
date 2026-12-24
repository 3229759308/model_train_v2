"""Deterministic preprocessing and domain-safe augmentations for 4-corner armor detection.

Domain invariants enforced here:
- Letterbox matches the deployment contract: RGB float32 / 255.0, centered resize, pad=114/255.0.
- Horizontal flip permutes the 4 corners using HFLIP_CORNER_INDICES = (3, 2, 1, 0) (LT<->RT, LB<->RB).
- Vertical flip (flipud) and HSV color jitter are forbidden because they break armor geometry/colors.
- Out-of-bounds corners after geometric transforms are marked invisible so they don't pollute regression loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .schema import HFLIP_CORNER_INDICES, LETTERBOX_PAD_VALUE


@dataclass(frozen=True, slots=True)
class LetterboxMeta:
    """Reversible coordinate mapping between original image pixels and model input pixels."""

    orig_h: int
    orig_w: int
    input_h: int
    input_w: int
    scale: float
    pad_left: int
    pad_top: int

    def orig_to_input_points(self, pts: np.ndarray) -> np.ndarray:
        """Map (..., 2) points from original image pixels to model input pixels."""
        out = pts.astype(np.float32, copy=True)
        out[..., 0] = out[..., 0] * self.scale + self.pad_left
        out[..., 1] = out[..., 1] * self.scale + self.pad_top
        return out

    def input_to_orig_points(self, pts: np.ndarray) -> np.ndarray:
        """Map (..., 2) points from model input pixels back to original image pixels."""
        out = pts.astype(np.float32, copy=True)
        out[..., 0] = (out[..., 0] - self.pad_left) / self.scale
        out[..., 1] = (out[..., 1] - self.pad_top) / self.scale
        return out

    def orig_to_input_boxes(self, boxes_xyxy: np.ndarray) -> np.ndarray:
        """Map (N, 4) xyxy boxes from original pixels to model input pixels."""
        out = boxes_xyxy.astype(np.float32, copy=True)
        out[:, [0, 2]] = out[:, [0, 2]] * self.scale + self.pad_left
        out[:, [1, 3]] = out[:, [1, 3]] * self.scale + self.pad_top
        return out


def letterbox_image(
    image_bgr: np.ndarray,
    input_size: tuple[int, int] = (640, 640),
    pad_value: int = LETTERBOX_PAD_VALUE,
) -> tuple[np.ndarray, LetterboxMeta]:
    """Aspect-ratio preserving centered letterbox matching deployment contract."""
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 BGR image, got shape {image_bgr.shape}")

    orig_h, orig_w = image_bgr.shape[:2]
    input_h, input_w = input_size
    scale = min(input_h / orig_h, input_w / orig_w)
    resized_w = max(1, round(orig_w * scale))
    resized_h = max(1, round(orig_h * scale))
    pad_left = (input_w - resized_w) // 2
    pad_top = (input_h - resized_h) // 2

    resized = cv2.resize(image_bgr, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_h, input_w, 3), pad_value, dtype=np.uint8)
    canvas[pad_top : pad_top + resized_h, pad_left : pad_left + resized_w] = resized

    meta = LetterboxMeta(
        orig_h=orig_h,
        orig_w=orig_w,
        input_h=input_h,
        input_w=input_w,
        scale=scale,
        pad_left=pad_left,
        pad_top=pad_top,
    )
    return canvas, meta


def bgr_to_chw_float_tensor(image_bgr: np.ndarray) -> torch.Tensor:
    """Convert HxWx3 uint8 BGR image to 3xHxW float32 RGB tensor normalized to [0, 1]."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    chw = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return torch.from_numpy(chw)


def preprocess_bgr_to_tensor(
    image_bgr: np.ndarray,
    input_size: tuple[int, int] = (640, 640),
) -> tuple[np.ndarray, LetterboxMeta]:
    """Prepare a [1, 3, H, W] float32 RGB numpy blob for ONNX / OpenVINO inference."""
    canvas, meta = letterbox_image(image_bgr, input_size=input_size)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    blob = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return blob[None, ...], meta


def apply_horizontal_flip(
    image: np.ndarray,
    bboxes_xyxy: np.ndarray,
    keypoints_xy: np.ndarray,
    kpt_visible: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Horizontally flip image, boxes, and 4 corners with strict LT<->RT / LB<->RB permutation."""
    _, width = image.shape[:2]
    flipped_image = np.ascontiguousarray(image[:, ::-1, :])

    if len(bboxes_xyxy) == 0:
        return (
            flipped_image,
            bboxes_xyxy.copy(),
            keypoints_xy.copy(),
            kpt_visible.copy(),
        )

    flipped_kpts = keypoints_xy.copy()
    flipped_kpts[..., 0] = float(width) - flipped_kpts[..., 0]
    perm = list(HFLIP_CORNER_INDICES)
    flipped_kpts = flipped_kpts[:, perm, :]
    flipped_vis = kpt_visible[:, perm].copy()

    # Flip boxes and verify alignment with transformed corners
    flipped_boxes = bboxes_xyxy.copy()
    x1 = float(width) - bboxes_xyxy[:, 2]
    x2 = float(width) - bboxes_xyxy[:, 0]
    flipped_boxes[:, 0] = np.clip(x1, 0.0, float(width))
    flipped_boxes[:, 2] = np.clip(x2, 0.0, float(width))

    return flipped_image, flipped_boxes, flipped_kpts, flipped_vis


def apply_random_affine(
    image: np.ndarray,
    bboxes_xyxy: np.ndarray,
    keypoints_xy: np.ndarray,
    kpt_visible: np.ndarray,
    class_ids: np.ndarray,
    color_ids: np.ndarray,
    scale_range: tuple[float, float] = (0.75, 1.25),
    translate_frac: float = 0.1,
    degrees: float = 0.0,
    min_box_size: float = 4.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply scale, translation, and optional small rotation in input canvas space."""
    gen = rng if rng is not None else np.random.default_rng()
    height, width = image.shape[:2]

    scale = float(gen.uniform(scale_range[0], scale_range[1]))
    angle = float(gen.uniform(-degrees, degrees)) if degrees > 0.0 else 0.0
    tx = float(gen.uniform(-translate_frac, translate_frac)) * width
    ty = float(gen.uniform(-translate_frac, translate_frac)) * height

    cx, cy = width * 0.5, height * 0.5
    mat = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty

    warped = cv2.warpAffine(
        image,
        mat,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(LETTERBOX_PAD_VALUE, LETTERBOX_PAD_VALUE, LETTERBOX_PAD_VALUE),
    )

    if len(class_ids) == 0:
        return warped, bboxes_xyxy, keypoints_xy, kpt_visible, class_ids, color_ids

    # Transform all 4 corners: (N, 4, 2)
    n_inst = keypoints_xy.shape[0]
    ones = np.ones((n_inst, 4, 1), dtype=np.float32)
    pts_hom = np.concatenate([keypoints_xy, ones], axis=-1)  # (N, 4, 3)
    new_kpts = np.einsum("ij,nkj->nki", mat.astype(np.float32), pts_hom)

    # Mark out-of-bounds corners as invisible (never supervise OOB points)
    in_bounds = (
        (new_kpts[..., 0] >= 0.0)
        & (new_kpts[..., 0] <= float(width))
        & (new_kpts[..., 1] >= 0.0)
        & (new_kpts[..., 1] <= float(height))
    )
    new_vis = kpt_visible & in_bounds

    # Recompute tight clipped bounding boxes from transformed 4 corners
    x_min = np.clip(new_kpts[..., 0].min(axis=1), 0.0, float(width))
    y_min = np.clip(new_kpts[..., 1].min(axis=1), 0.0, float(height))
    x_max = np.clip(new_kpts[..., 0].max(axis=1), 0.0, float(width))
    y_max = np.clip(new_kpts[..., 1].max(axis=1), 0.0, float(height))
    new_boxes = np.stack([x_min, y_min, x_max, y_max], axis=-1).astype(np.float32)

    box_w = new_boxes[:, 2] - new_boxes[:, 0]
    box_h = new_boxes[:, 3] - new_boxes[:, 1]
    keep = (box_w >= min_box_size) & (box_h >= min_box_size) & (new_vis.sum(axis=1) >= 2)

    return (
        warped,
        new_boxes[keep],
        new_kpts[keep].astype(np.float32),
        new_vis[keep],
        class_ids[keep],
        color_ids[keep],
    )


def apply_safe_photometric(
    image: np.ndarray,
    brightness_delta: float = 18.0,
    contrast_delta: float = 0.15,
    gamma_max: float = 1.15,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply hue-preserving uniform brightness/contrast/gamma jitter via a fast uint8 LUT.

    Applies the exact same monotonic transfer curve across B, G, and R channels so red/blue/dark
    armor chromaticity is preserved while improving field exposure robustness.
    """
    gen = rng if rng is not None else np.random.default_rng()
    alpha = float(gen.uniform(1.0 - contrast_delta, 1.0 + contrast_delta))
    beta = float(gen.uniform(-brightness_delta, brightness_delta))
    gmax = max(1.0, float(gamma_max))
    gamma = float(gen.uniform(1.0 / gmax, gmax))

    lut_x = np.arange(256, dtype=np.float32)
    lut_y = np.clip(((lut_x / 255.0) ** gamma) * 255.0 * alpha + beta, 0.0, 255.0).astype(np.uint8)
    return cv2.LUT(image, lut_y)


def apply_mild_blur(
    image: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply mild Gaussian defocus or short linear motion blur simulating gimbal motion."""
    gen = rng if rng is not None else np.random.default_rng()
    ksize = 3 if gen.random() < 0.7 else 5
    if gen.random() < 0.5:
        return cv2.GaussianBlur(image, (ksize, ksize), 0)

    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0 / float(ksize)
    angle = float(gen.uniform(0.0, 180.0))
    center = (ksize * 0.5 - 0.5, ksize * 0.5 - 0.5)
    rot = cv2.getRotationMatrix2D(center, angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (ksize, ksize))
    ksum = float(kernel.sum())
    if ksum > 1e-6:
        kernel /= ksum
    else:
        kernel[ksize // 2, ksize // 2] = 1.0
    return cv2.filter2D(image, -1, kernel)


@dataclass(frozen=True, slots=True)
class TrainAugmentConfig:
    """Domain-safe training augmentation settings.

    Vertical flip and HSV jitter are intentionally omitted because they violate armor geometry/color.
    """

    input_size: tuple[int, int] = (640, 640)
    hflip_prob: float = 0.5
    affine_prob: float = 0.8
    scale_range: tuple[float, float] = (0.75, 1.25)
    translate_frac: float = 0.1
    degrees: float = 0.0
    min_box_size: float = 4.0
    photometric_prob: float = 0.0
    brightness_delta: float = 18.0
    contrast_delta: float = 0.15
    gamma_max: float = 1.15
    blur_prob: float = 0.0


class TrainAugmentPipeline:
    """Callable transform applying letterbox + domain-safe geometric/photometric augmentations."""

    def __init__(self, config: TrainAugmentConfig):
        self.cfg = config
        # Shared-memory flag propagates Stage-2 close-augment across persistent DataLoader workers
        self._close_augment = torch.zeros((), dtype=torch.bool).share_memory_()

    def set_close_augment(self, enabled: bool) -> None:
        """Toggle Stage-2 fine-tuning mode (disables affine/blur/photometric, keeps hflip)."""
        self._close_augment.fill_(bool(enabled))

    @property
    def close_augment_enabled(self) -> bool:
        return bool(self._close_augment.item())

    def __call__(
        self,
        image_bgr: np.ndarray,
        bboxes_xyxy: np.ndarray,
        keypoints_xy: np.ndarray,
        kpt_visible: np.ndarray,
        class_ids: np.ndarray,
        color_ids: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> tuple[
        torch.Tensor, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, LetterboxMeta
    ]:
        gen = rng if rng is not None else np.random.default_rng()
        canvas, meta = letterbox_image(image_bgr, input_size=self.cfg.input_size)

        boxes = meta.orig_to_input_boxes(bboxes_xyxy) if len(bboxes_xyxy) else bboxes_xyxy.copy()
        kpts = meta.orig_to_input_points(keypoints_xy) if len(keypoints_xy) else keypoints_xy.copy()
        vis = kpt_visible.copy()
        cls_ids = class_ids.copy()
        col_ids = color_ids.copy()

        if self.cfg.hflip_prob > 0.0 and gen.random() < self.cfg.hflip_prob:
            canvas, boxes, kpts, vis = apply_horizontal_flip(canvas, boxes, kpts, vis)

        if not self.close_augment_enabled:
            if self.cfg.affine_prob > 0.0 and gen.random() < self.cfg.affine_prob:
                canvas, boxes, kpts, vis, cls_ids, col_ids = apply_random_affine(
                    canvas,
                    boxes,
                    kpts,
                    vis,
                    cls_ids,
                    col_ids,
                    scale_range=self.cfg.scale_range,
                    translate_frac=self.cfg.translate_frac,
                    degrees=self.cfg.degrees,
                    min_box_size=self.cfg.min_box_size,
                    rng=gen,
                )

            if self.cfg.photometric_prob > 0.0 and gen.random() < self.cfg.photometric_prob:
                canvas = apply_safe_photometric(
                    canvas,
                    brightness_delta=self.cfg.brightness_delta,
                    contrast_delta=self.cfg.contrast_delta,
                    gamma_max=self.cfg.gamma_max,
                    rng=gen,
                )

            if self.cfg.blur_prob > 0.0 and gen.random() < self.cfg.blur_prob:
                canvas = apply_mild_blur(canvas, rng=gen)

        tensor = bgr_to_chw_float_tensor(canvas)
        return tensor, boxes, kpts, vis, cls_ids, col_ids, meta


class ValTransformPipeline:
    """Deterministic validation/test transform (pure letterbox, zero randomness)."""

    def __init__(self, input_size: tuple[int, int] = (640, 640)):
        self.input_size = input_size

    def __call__(
        self,
        image_bgr: np.ndarray,
        bboxes_xyxy: np.ndarray,
        keypoints_xy: np.ndarray,
        kpt_visible: np.ndarray,
        class_ids: np.ndarray,
        color_ids: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> tuple[
        torch.Tensor, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, LetterboxMeta
    ]:
        del rng
        canvas, meta = letterbox_image(image_bgr, input_size=self.input_size)
        boxes = meta.orig_to_input_boxes(bboxes_xyxy) if len(bboxes_xyxy) else bboxes_xyxy.copy()
        kpts = meta.orig_to_input_points(keypoints_xy) if len(keypoints_xy) else keypoints_xy.copy()
        tensor = bgr_to_chw_float_tensor(canvas)
        return (
            tensor,
            boxes,
            kpts,
            kpt_visible.copy(),
            class_ids.copy(),
            color_ids.copy(),
            meta,
        )
