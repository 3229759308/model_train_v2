"""Data contracts, manifest loading, recording-group splitting, and transforms."""

from .datamodule import ArmorPoseColorDataModule
from .dataset import ArmorPoseColorDataset, collate_armor_batch
from .schema import (
    CLASS_NAMES,
    COLOR_NAMES,
    HFLIP_CORNER_INDICES,
    LETTERBOX_PAD_VALUE,
    NUM_CLASSES,
    NUM_COLORS,
    NUM_CORNERS,
    OUTPUT_FIELDS,
    POINT_NAMES,
    RAW_TO_COMPACT_CLASS_ID,
    DatasetCatalog,
    SampleRecord,
    load_manifest,
    load_shenzhen_label_dir,
    read_label_file,
    read_shenzhen_json_label,
)
from .split import RecordingSplit, load_explicit_split, recording_group_id, split_by_recording
from .transforms import (
    LetterboxMeta,
    TrainAugmentConfig,
    TrainAugmentPipeline,
    ValTransformPipeline,
    letterbox_image,
    preprocess_bgr_to_tensor,
)

__all__ = [
    "ArmorPoseColorDataModule",
    "ArmorPoseColorDataset",
    "CLASS_NAMES",
    "COLOR_NAMES",
    "DatasetCatalog",
    "HFLIP_CORNER_INDICES",
    "LETTERBOX_PAD_VALUE",
    "LetterboxMeta",
    "NUM_CLASSES",
    "NUM_COLORS",
    "NUM_CORNERS",
    "OUTPUT_FIELDS",
    "POINT_NAMES",
    "RAW_TO_COMPACT_CLASS_ID",
    "RecordingSplit",
    "SampleRecord",
    "TrainAugmentConfig",
    "TrainAugmentPipeline",
    "ValTransformPipeline",
    "collate_armor_batch",
    "letterbox_image",
    "load_explicit_split",
    "load_manifest",
    "load_shenzhen_label_dir",
    "preprocess_bgr_to_tensor",
    "read_label_file",
    "read_shenzhen_json_label",
    "recording_group_id",
    "split_by_recording",
]
