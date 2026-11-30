"""Strict static-image features. Never invent a time sequence from still photos."""

import json
import math
import random
from pathlib import Path

FEATURE_NAMES = [
    "headX", "headY", "headZ", "earX", "earY", "earZ",
    "faceScale", "pitch", "yaw", "roll", "shoulderTilt", "shoulderScale",
]

IMAGE_LABELS = ["neutral", "forward"]
VIEWS = ("front", "left", "right")
MODEL_VIEWS = ("front", "profile", "left", "right")


def load_image_features(path, view):
    if view not in MODEL_VIEWS:
        raise ValueError("Select exactly one supported view")
    records = []
    seen = set()
    excluded = {"otherView": 0, "sleepOrDown": 0, "exactDuplicates": 0}
    hashes = {}
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as error:
            raise ValueError(f"line {line_number}: invalid JSON") from error
        if not isinstance(row, dict):
            raise ValueError(f"line {line_number}: expected object")
        for field in ("id", "group"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"line {line_number}: nonempty {field} required")
        # Some public releases reuse a numeric stem across different views.
        # Their complete, unique source filename is the image identity.
        if isinstance(row.get("sourceFileName"), str) and row["sourceFileName"].strip():
            row["sourceId"] = row["id"]
            row["id"] = row["sourceFileName"]
        if row["id"] in seen:
            raise ValueError(f"duplicate image id: {row['id']}")
        seen.add(row["id"])
        if row.get("view") not in VIEWS:
            raise ValueError(f"line {line_number}: invalid view")
        if row.get("label") in ("sleep", "down"):
            excluded["sleepOrDown"] += 1
            continue
        if row.get("label") not in IMAGE_LABELS:
            raise ValueError(f"line {line_number}: expected neutral/forward; sleep is excluded, never mapped to down")
        if row["view"] not in (("left", "right") if view == "profile" else (view,)):
            excluded["otherView"] += 1
            continue
        features = row.get("features")
        if not isinstance(features, list) or len(features) != len(FEATURE_NAMES) or any(
                isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in features):
            raise ValueError(f"line {line_number}: expected 12 finite numeric features")
        if "featureNames" in row and row["featureNames"] != FEATURE_NAMES:
            raise ValueError(f"line {line_number}: feature order mismatch")
        row["features"] = [float(value) for value in features]
        image_hash = row.get("imageSha256", row.get("sha256"))
        if image_hash is not None:
            if not isinstance(image_hash, str) or len(image_hash) != 64 or any(character not in "0123456789abcdef" for character in image_hash.lower()):
                raise ValueError(f"line {line_number}: imageSha256 must be a SHA-256 hex string")
            image_hash = image_hash.lower()
            if image_hash in hashes:
                original = hashes[image_hash]
                if original["label"] != row["label"] or original["view"] != row["view"]:
                    raise ValueError(f"exact duplicate {row['id']} has conflicting labels/views")
                if original["group"] != row["group"]:
                    raise ValueError(f"exact duplicate {row['id']} spans different groups; merge duplicate groups before splitting")
                excluded["exactDuplicates"] += 1
                continue
            hashes[image_hash] = row
        records.append(row)
    if not records:
        raise ValueError(f"No usable {view} image features")
    return records, excluded


def split_image_groups(records, seed=42):
    """Deterministic label-balanced group split; features/model scores never select groups."""
    groups = sorted({row["group"] for row in records})
    if len(groups) < 2:
        raise ValueError("At least two independent groups are required; never split one person's photos randomly")
    count_test = max(1, round(len(groups) * .2))
    count_validation = max(1, round(len(groups) * .2)) if len(groups) >= 3 else 0
    while count_test + count_validation >= len(groups):
        if count_test > 1:
            count_test -= 1
        else:
            count_validation -= 1
    randomizer = random.Random(seed)
    overall_forward = sum(row["label"] == "forward" for row in records) / len(records)
    best = None
    best_score = float("inf")
    for _ in range(2000):
        shuffled = groups[:]
        randomizer.shuffle(shuffled)
        test = set(shuffled[:count_test])
        validation = set(shuffled[count_test:count_test + count_validation])
        split = {"train": [], "validation": [], "test": []}
        for row in records:
            key = "test" if row["group"] in test else "validation" if row["group"] in validation else "train"
            split[key].append(row)
        active = [rows for rows in split.values() if rows]
        if any({row["label"] for row in rows} != set(IMAGE_LABELS) for rows in active):
            continue
        score = sum(abs(sum(row["label"] == "forward" for row in rows) / len(rows) - overall_forward) for rows in active)
        score += abs(len(split["test"]) / len(records) - count_test / len(groups))
        if count_validation:
            score += abs(len(split["validation"]) / len(records) - count_validation / len(groups))
        if score < best_score:
            best, best_score = split, score
    if best is None:
        raise ValueError("Cannot make disjoint groups with both labels in each split. Collect more groups or correct source grouping.")
    return best
