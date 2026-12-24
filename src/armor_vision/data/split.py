"""Recording-group train/val splitting (leak-free & aligned with legacy seed=0 baseline)."""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random

from .schema import DatasetCatalog, SampleRecord

log = logging.getLogger(__name__)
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


def recording_group_id(group: tuple[Path, str]) -> str:
    """Format a canonical POSIX recording identifier matching splits.json entries."""
    parent, stem = group
    if parent == Path("."):
        return stem
    if parent.name == stem:
        return parent.as_posix()
    return (parent / stem).as_posix()


def load_explicit_split(catalog: DatasetCatalog, splits_path: Path) -> RecordingSplit:
    """Load an explicit recording-level train/val split from a splits.json file."""
    payload = json.loads(splits_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {splits_path}")

    train_ids = {str(item) for item in payload.get("train_recordings", [])}
    val_ids = {str(item) for item in payload.get("val_recordings", [])}
    overlap = train_ids & val_ids
    if overlap:
        raise ValueError(f"Overlapping recordings in {splits_path}: {sorted(overlap)[:5]}")

    recordings: dict[tuple[Path, str], list[SampleRecord]] = defaultdict(list)
    for rec in catalog.records:
        recordings[recording_group_key(rec)].append(rec)

    train_groups: set[tuple[Path, str]] = set()
    val_groups: set[tuple[Path, str]] = set()
    unassigned: list[str] = []
    for group in sorted(recordings):
        rec_id = recording_group_id(group)
        if rec_id in train_ids:
            train_groups.add(group)
        elif rec_id in val_ids:
            val_groups.add(group)
        else:
            unassigned.append(rec_id)

    if unassigned:
        raise ValueError(
            f"Recordings missing from {splits_path}: {unassigned[:5]} (total {len(unassigned)})"
        )
    if not train_groups or not val_groups:
        raise ValueError(
            f"Explicit split in {splits_path} must contain non-empty train and val recordings"
        )

    train_records = tuple(
        sorted(
            (rec for g in train_groups for rec in recordings[g]),
            key=lambda r: str(r.relative_image),
        )
    )
    val_records = tuple(
        sorted(
            (rec for g in val_groups for rec in recordings[g]),
            key=lambda r: str(r.relative_image),
        )
    )
    return RecordingSplit(
        train=train_records,
        val=val_records,
        train_groups=frozenset(train_groups),
        val_groups=frozenset(val_groups),
    )


def split_by_recording(
    catalog: DatasetCatalog,
    val_fraction: float = 0.2,
    seed: int = 0,
    *,
    splits_path: str | Path | None = None,
    use_explicit_splits: bool = True,
) -> RecordingSplit:
    """Split dataset samples by source recording group.

    If a sibling `splits.json` exists alongside `catalog.manifest_path` (or `splits_path` is
    provided) and `use_explicit_splits=True`, loads the frozen recording split directly.
    Otherwise falls back to the deterministic recording-group split algorithm.
    """
    explicit_file: Path | None = None
    if splits_path is not None:
        explicit_file = Path(splits_path).expanduser().resolve(strict=True)
    elif use_explicit_splits and catalog.manifest_path.is_file():
        candidate = catalog.manifest_path.with_name("splits.json")
        if candidate.is_file():
            explicit_file = candidate

    if explicit_file is not None:
        log.info("Using explicit recording split from %s", explicit_file)
        return load_explicit_split(catalog, explicit_file)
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
