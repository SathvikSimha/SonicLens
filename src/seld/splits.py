"""Deterministic room-disjoint STARSS23 train/val/test split policy for SonicLens."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Sequence

_ROOM_PATTERN = re.compile(r"(room\d+)")


def extract_room_key(recording_id: str) -> str:
    """Extract a partition-scoped room key (e.g. ``dev-train-sony/room21``)."""
    partition = recording_id.split("/", 1)[0] if "/" in recording_id else ""
    match = _ROOM_PATTERN.search(recording_id)
    if match:
        room = match.group(1)
        return f"{partition}/{room}" if partition else room
    return recording_id


def build_starss23_split_manifest(
    recording_ids: Sequence[str],
    val_ratio: float = 0.2,
    seed: int = 42,
    train_partitions: Sequence[str] = ("dev-train-sony", "dev-train-tau"),
    test_partitions: Sequence[str] = ("dev-test-sony", "dev-test-tau"),
) -> dict[str, Any]:
    """Build a room-disjoint ``train`` / ``val`` / ``test`` manifest from STARSS23 IDs.

    Validation recordings are carved out of ``train_partitions`` at the room level
    so no acoustic room appears in both ``train`` and ``val``. ``test_partitions``
    are kept strictly in ``test``.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}.")

    rng = random.Random(seed)
    train_part_set = set(train_partitions)
    test_part_set = set(test_partitions)

    by_partition_rooms: dict[str, dict[str, list[str]]] = {p: {} for p in train_partitions}
    test_ids: list[str] = []

    for rec_id in sorted(set(recording_ids)):
        partition = rec_id.split("/", 1)[0] if "/" in rec_id else ""
        if partition in train_part_set:
            room_key = extract_room_key(rec_id)
            by_partition_rooms.setdefault(partition, {}).setdefault(room_key, []).append(rec_id)
        elif partition in test_part_set:
            test_ids.append(rec_id)

    train_ids: list[str] = []
    val_ids: list[str] = []
    val_rooms: list[str] = []
    train_rooms: list[str] = []

    for partition in sorted(by_partition_rooms):
        rooms = sorted(by_partition_rooms[partition].keys())
        if not rooms:
            continue
        rng.shuffle(rooms)
        n_val = max(1, round(len(rooms) * val_ratio)) if len(rooms) >= 2 else 0
        part_val_rooms = sorted(rooms[:n_val])
        part_train_rooms = sorted(rooms[n_val:])

        val_rooms.extend(part_val_rooms)
        train_rooms.extend(part_train_rooms)

        for r in part_val_rooms:
            val_ids.extend(by_partition_rooms[partition][r])
        for r in part_train_rooms:
            train_ids.extend(by_partition_rooms[partition][r])

    train_ids.sort()
    val_ids.sort()
    test_ids.sort()

    return {
        "policy": "room_disjoint_dev_split",
        "seed": seed,
        "val_ratio": val_ratio,
        "train_partitions": list(train_partitions),
        "test_partitions": list(test_partitions),
        "train_rooms": sorted(train_rooms),
        "val_rooms": sorted(val_rooms),
        "counts": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
        },
        "splits": {
            "train": train_ids,
            "val": val_ids,
            "test": test_ids,
        },
    }


def save_split_manifest(manifest: dict[str, Any], path: str | Path) -> Path:
    """Write a split manifest to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def load_split_manifest(path: str | Path) -> dict[str, Any]:
    """Load a split manifest from JSON."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Split manifest not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))
