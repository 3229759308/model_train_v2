"""PyTorch Lightning DataModule encapsulating manifest loading, grouped split, and dataloaders."""

from __future__ import annotations

from pathlib import Path

import lightning as L
from torch.utils.data import DataLoader

from .dataset import ArmorPoseColorDataset, collate_armor_batch
from .schema import DatasetCatalog, load_manifest
from .split import RecordingSplit, split_by_recording
from .transforms import TrainAugmentConfig, TrainAugmentPipeline, ValTransformPipeline


class ArmorPoseColorDataModule(L.LightningDataModule):
    """LightningDataModule for leak-free recording-group armor detection training."""

    def __init__(
        self,
        manifest_path: str | Path,
        image_root: str | Path | None = None,
        input_size: tuple[int, int] | list[int] = (640, 640),
        val_fraction: float = 0.2,
        split_seed: int = 0,
        batch_size: int = 16,
        val_batch_size: int | None = None,
        num_workers: int = 4,
        pin_memory: bool = True,
        hflip_prob: float = 0.5,
        affine_prob: float = 0.8,
        scale_range: tuple[float, float] | list[float] = (0.75, 1.25),
        translate_frac: float = 0.1,
        degrees: float = 0.0,
        min_box_size: float = 4.0,
        photometric_prob: float = 0.0,
        brightness_delta: float = 18.0,
        contrast_delta: float = 0.15,
        gamma_max: float = 1.15,
        blur_prob: float = 0.0,
        train_limit: int | None = None,
        val_limit: int | None = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.manifest_path = Path(manifest_path)
        self.image_root = Path(image_root) if image_root else None
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.val_fraction = float(val_fraction)
        self.split_seed = int(split_seed)
        self.batch_size = int(batch_size)
        self.val_batch_size = int(val_batch_size) if val_batch_size else int(batch_size)
        self.num_workers = int(num_workers)
        self.pin_memory = bool(pin_memory)
        self.train_limit = train_limit
        self.val_limit = val_limit

        self.augment_cfg = TrainAugmentConfig(
            input_size=self.input_size,
            hflip_prob=float(hflip_prob),
            affine_prob=float(affine_prob),
            scale_range=(float(scale_range[0]), float(scale_range[1])),
            translate_frac=float(translate_frac),
            degrees=float(degrees),
            min_box_size=float(min_box_size),
            photometric_prob=float(photometric_prob),
            brightness_delta=float(brightness_delta),
            contrast_delta=float(contrast_delta),
            gamma_max=float(gamma_max),
            blur_prob=float(blur_prob),
        )
        self._train_transform = TrainAugmentPipeline(self.augment_cfg)

        self.catalog: DatasetCatalog | None = None
        self.split: RecordingSplit | None = None
        self.train_dataset: ArmorPoseColorDataset | None = None
        self.val_dataset: ArmorPoseColorDataset | None = None

    def set_close_augment(self, enabled: bool) -> None:
        """Toggle Stage-2 close-augment mode on the training transform (safe across workers)."""
        self._train_transform.set_close_augment(enabled)

    def setup(self, stage: str | None = None) -> None:
        if self.catalog is None:
            self.catalog = load_manifest(self.manifest_path, image_root_override=self.image_root)
            self.split = split_by_recording(
                self.catalog,
                val_fraction=self.val_fraction,
                seed=self.split_seed,
            )

        assert self.split is not None
        if stage in (None, "fit") and self.train_dataset is None:
            train_records = (
                self.split.train[: self.train_limit]
                if self.train_limit is not None
                else self.split.train
            )
            self.train_dataset = ArmorPoseColorDataset(
                records=train_records,
                transform=self._train_transform,
            )

        if stage in (None, "fit", "validate", "test") and self.val_dataset is None:
            val_records = (
                self.split.val[: self.val_limit] if self.val_limit is not None else self.split.val
            )
            self.val_dataset = ArmorPoseColorDataset(
                records=val_records,
                transform=ValTransformPipeline(self.input_size),
            )

    def train_dataloader(self) -> DataLoader:
        assert self.train_dataset is not None, "Call setup('fit') before train_dataloader()"
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
            drop_last=len(self.train_dataset) >= self.batch_size,
            collate_fn=collate_armor_batch,
        )

    def val_dataloader(self) -> DataLoader:
        assert self.val_dataset is not None, "Call setup('validate') before val_dataloader()"
        return DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
            drop_last=False,
            collate_fn=collate_armor_batch,
        )

    def test_dataloader(self) -> DataLoader:
        return self.val_dataloader()
