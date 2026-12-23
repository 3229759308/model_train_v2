"""Recording-group train/val splitting (leak-free & aligned with legacy seed=0 baseline)."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random

from .schema import DatasetCatalog, SampleRecord

_FRAME_SUFFIX_RE = re.compile(r"_f\d+$")


@dataclass(frozen=True, slots=True)
class RecordingSplit:
    """Grouped train/val split guaranteeing disjoint recording sources."""

    train: tuple[SampleRecord, ...]
    val: tuple[SampleRecord, ...]
    train_groups: frozenset[tuple[Path, str]]
    val_groups: frozenset[tuple[Path, str]]


def recording_group_key(record: SampleRecord) -> tuple[Path, str]:
    """Derive the recording source key from the image's relative path and filename stem."""
    return (record.relative_image.parent, _FRAME_SUFFIX_RE.sub("", record.relative_image.stem))


def split_by_recording(
    catalog: DatasetCatalog,
    val_fraction: float = 0.2,
    seed: int = 0,
) -> RecordingSplit:
    """Split dataset samples by source recording group.

    Matches the legacy recording-group split algorithm bit-for-bit so that
    val_fraction=0.2, seed=0 yields the exact 5,389 train / 1,323 val split
    for apples-to-apples comparison against legacy baselines.
    """
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    recordings: dict[tuple[Path, str], list[SampleRecord]] = defaultdict(list)
    features: dict[tuple[Path, str], set[tuple[str, int]]] = defaultdict(set)

    for rec in catalog.records:
        group = recording_group_key(rec)
        recordings[group].append(rec)
        features[group].update(("class", int(v)) for v in rec.class_ids.flat)
        features[group].update(("color", int(v)) for v in rec.color_ids.flat)

    if len(recordings) < 2:
        raise ValueError("At least two source recordings are needed for a grouped train/val split")

    groups = sorted(recordings)
    val_count = min(max(1, round(len(groups) * val_fraction)), len(groups) - 1)
    observed = set().union(*features.values())
    eligible_for_val = {
        item for item in observed if sum(item in value for value in features.values()) > 1
    }
    all_groups = set(groups)
    rng = Random(seed)

    best_train: set[tuple[Path, str]] = set()
    best_val: set[tuple[Path, str]] = set()
    best_score = (-1, -1)

    for _ in range(128):
        val_groups = set(rng.sample(groups, val_count))
        train_groups = all_groups - val_groups
        train_features = set().union(*(features[g] for g in train_groups))
        val_features = set().union(*(features[g] for g in val_groups))
        score = (len(train_features), len(val_features & eligible_for_val))
        if score > best_score:
            best_train, best_val, best_score = train_groups, val_groups, score
        if score == (len(observed), len(eligible_for_val)):
            break

    if best_score[0] != len(observed):
        raise ValueError(
            "Requested grouped split would leave a class or color absent from training"
        )

    assert best_train.isdisjoint(best_val), "Train and val recording groups must be disjoint"

    train_records = tuple(
        sorted(
            (rec for g in best_train for rec in recordings[g]),
            key=lambda r: str(r.relative_image),
        )
    )
    val_records = tuple(
        sorted(
            (rec for g in best_val for rec in recordings[g]),
            key=lambda r: str(r.relative_image),
        )
    )

    return RecordingSplit(
        train=train_records,
        val=val_records,
        train_groups=frozenset(best_train),
        val_groups=frozenset(best_val),
    )
