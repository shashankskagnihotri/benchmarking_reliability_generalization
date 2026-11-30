"""Image shards cover a dataset once, and SAM 3 text is encoded once."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from semsegbench.vlseg.adapters.sam3 import CHUNK, SAM3Segmentor
from semsegbench.vlseg.manifest import experiment_for
from semsegbench.vlseg.metrics import metrics_from_counts
from semsegbench.vlseg.runner import (
    _save_state,
    assign_shards,
    counts_path,
    empty_counts,
    shard_bounds,
    summed_shard_counts,
)


def test_bounds_cover_ade_exactly():
    for shard_count in (8, 16, 6, 1):
        bounds = assign_shards(2000, shard_count)
        covered = []
        for start, stop in bounds:
            if start > stop:
                raise AssertionError(f"inverted slice {start}:{stop}")
            covered.extend(range(start, stop))
        if covered != list(range(2000)):
            raise AssertionError(f"{shard_count} shards do not cover 2000 images once")
        if len(set(covered)) != 2000:
            raise AssertionError("duplicate positions")
    # Remainder goes to the earlier shards and still leaves no gap.
    if [shard_bounds(10, i, 3) for i in range(3)] != [(0, 4), (4, 7), (7, 10)]:
        raise AssertionError("remainder split changed")


def test_merge_sums_shards_and_ignores_legacy_counts():
    ids = [f"img{i:04d}" for i in range(2000)]
    num_classes = 4
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        expected = empty_counts(num_classes)
        for shard_index, (start, stop) in enumerate(assign_shards(2000, 8)):
            part = empty_counts(num_classes)
            part = tuple(array + (shard_index + 1) for array in part)
            # One count unit per image, so the merged label area equals 2000.
            scale = np.zeros(num_classes, dtype=np.float64)
            scale[0] = stop - start
            part = (scale, scale.copy(), scale.copy(), scale.copy())
            expected = tuple(a + b for a, b in zip(expected, part))
            _save_state(counts_path(run_dir, shard_index, 8), ids[start:stop], part)
        legacy = empty_counts(num_classes)
        legacy = tuple(array + 10_000 for array in legacy)
        _save_state(run_dir / "counts.npz", ids[:6], legacy)
        merged = summed_shard_counts(run_dir, ids, 8, num_classes)
        if not all(np.array_equal(a, b) for a, b in zip(merged, expected)):
            raise AssertionError("merged counts do not equal the sum of the shards")
        if float(merged[3][0]) != 2000:
            raise AssertionError(f"label area {merged[3][0]} is not 2000")
        summary = metrics_from_counts(*merged)["summary"]
        if summary["mIoU"] != 100.0:
            raise AssertionError(f"merged mIoU {summary['mIoU']}")
        # A 16-way layout must not silently read the 8-way files.
        try:
            summed_shard_counts(run_dir, ids, 16, num_classes)
        except RuntimeError as exc:
            if "missing shard counts" not in str(exc):
                raise
        else:
            raise AssertionError("16-way merge accepted 8-way files")


def test_merge_rejects_gaps_and_duplicates():
    ids = [f"img{i:04d}" for i in range(8)]
    num_classes = 2
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        bounds = assign_shards(8, 2)
        for shard_index, (start, stop) in enumerate(bounds):
            part = empty_counts(num_classes)
            _save_state(counts_path(run_dir, shard_index, 2), ids[start:stop], part)
        # Overwrite shard 1 with a repeated id from shard 0 and a hole.
        start, stop = bounds[1]
        leaked = [ids[0], *ids[start + 1 : stop]]
        _save_state(counts_path(run_dir, 1, 2), leaked, empty_counts(num_classes))
        try:
            summed_shard_counts(run_dir, ids, 2, num_classes)
        except RuntimeError:
            return
        raise AssertionError("gap and duplicate were accepted")


def test_sam3_attack_rows_and_chunk():
    if CHUNK != 8:
        raise AssertionError(f"CHUNK is {CHUNK}, expected 8")
    for index in range(30, 36):
        spec = experiment_for("adversarial", index)
        if spec["model_key"] != "sam3" or spec["dataset"] != "ade20k":
            raise AssertionError(f"adversarial[{index}] is {spec['experiment_id']}")
        if spec["evaluation_type"] != "adversarial":
            raise AssertionError(spec["experiment_id"])
    if experiment_for("adversarial", 29)["model_key"] == "sam3":
        raise AssertionError("attack index 29 is SAM 3; the shard window would be wrong")


def test_text_features_cached_once_and_detached():
    segmentor = SAM3Segmentor.__new__(SAM3Segmentor)
    segmentor.nouns = ("cat", "dog")
    segmentor._text_cache = None
    segmentor._text_cache_device = None
    calls = {"n": 0}

    class Backbone:
        def forward_text(self, nouns, device="cpu"):
            calls["n"] += 1
            values = torch.arange(len(nouns), dtype=torch.float32)
            return {"language_features": values, "note": "kept"}

    class Model:
        backbone = Backbone()

    segmentor.model = Model()
    device = torch.device("cpu")
    first = segmentor._text_features(device)
    second = segmentor._text_features(device)
    if calls["n"] != 1:
        raise AssertionError(f"forward_text ran {calls['n']} times")
    if first["language_features"].requires_grad or second["language_features"].requires_grad:
        raise AssertionError("cached text requires grad")
    if not torch.equal(first["language_features"], second["language_features"]):
        raise AssertionError("cached text values differ")
    if first["language_features"].data_ptr() == segmentor._text_cache["language_features"].data_ptr():
        raise AssertionError("scores() was handed the cached storage")
    first["language_features"].add_(1)
    third = segmentor._text_features(device)
    if calls["n"] != 1:
        raise AssertionError("an edited clone recomputed the text")
    if not torch.equal(third["language_features"], torch.arange(2, dtype=torch.float32)):
        raise AssertionError("the cache was edited in place")
    if third["note"] != "kept":
        raise AssertionError("non-tensor text entries were dropped")


if __name__ == "__main__":
    test_bounds_cover_ade_exactly()
    test_merge_sums_shards_and_ignores_legacy_counts()
    test_merge_rejects_gaps_and_duplicates()
    test_sam3_attack_rows_and_chunk()
    test_text_features_cached_once_and_detached()
    print("shard tests passed")
