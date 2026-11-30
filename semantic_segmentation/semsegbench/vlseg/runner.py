"""Run one manifest entry to completion, with exact-image resumption.

A shard evaluates a disjoint slice of that list and writes only its own
counts file. It does not write metrics.json. merge_experiment sums the shard
counts with the same metric code once the slices cover every image id once.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .attacks import ITERATIONS, attack_image
from .corruptions import apply_corruption
from .data import IGNORE_INDEX, list_samples, load_sample
from .manifest import RESULTS_DIR, experiment_for
from .metrics import add_counts, empty_counts, intersect_and_union, metrics_from_counts
from .prompts import class_names

RUNS = RESULTS_DIR / "runs"


def git_revision() -> str:
    repo = Path(__file__).resolve().parents[3]
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _atomic_write(path: Path, payload: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _load_state(path: Path, num_classes: int):
    if not path.exists():
        return {}, empty_counts(num_classes)
    state = np.load(path, allow_pickle=False)
    ids = [str(image_id) for image_id in state["image_ids"].tolist()]
    counts = tuple(state[name] for name in ("intersect", "union", "pred", "label"))
    per_image = {image_id: index for index, image_id in enumerate(ids)}
    if len(per_image) != len(ids):
        raise RuntimeError(f"duplicate image ids in {path}")
    return {"ids": ids, "index": per_image}, counts


def _save_state(path: Path, image_ids, counts):
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez(
        temporary,
        image_ids=np.asarray(image_ids),
        intersect=counts[0],
        union=counts[1],
        pred=counts[2],
        label=counts[3],
    )
    os.replace(temporary, path)


def counts_path(run_dir: Path, shard_index: int | None = None, shard_count: int | None = None) -> Path:
    """Unsharded runs use counts.npz. Shards never do, so a partial run is not mixed in."""
    if shard_index is None and shard_count is None:
        return run_dir / "counts.npz"
    if shard_index is None or shard_count is None:
        raise RuntimeError("shard index and shard count are both required")
    if shard_count < 1 or not 0 <= int(shard_index) < int(shard_count):
        raise RuntimeError(f"bad shard {shard_index}/{shard_count}")
    return run_dir / f"counts.shard{int(shard_index):04d}of{int(shard_count):04d}.npz"


def ranges_path(run_dir: Path, shard_index: int, shard_count: int) -> Path:
    return run_dir / f"ranges.shard{int(shard_index):04d}of{int(shard_count):04d}.json"


def shard_bounds(n: int, shard_index: int, shard_count: int) -> tuple[int, int]:
    """Contiguous half-open slice. Earlier shards take the remainder so the union is exact."""
    if shard_count < 1:
        raise RuntimeError(f"shard count {shard_count}")
    if not 0 <= shard_index < shard_count:
        raise RuntimeError(f"shard index {shard_index} is outside 0..{shard_count - 1}")
    if n < 0:
        raise RuntimeError(f"image count {n}")
    base, extra = divmod(n, shard_count)
    start = shard_index * base + min(shard_index, extra)
    stop = start + base + (1 if shard_index < extra else 0)
    return start, stop


def assign_shards(n: int, shard_count: int) -> list[tuple[int, int]]:
    bounds = [shard_bounds(n, shard_index, shard_count) for shard_index in range(shard_count)]
    covered = [index for start, stop in bounds for index in range(start, stop)]
    if covered != list(range(n)):
        raise RuntimeError(f"shards cover {len(covered)} positions for {n} images")
    return bounds


def merge_counts(id_lists, shard_counts, expected_ids, num_classes: int):
    """Sum shard counts after the ids cover expected_ids once."""
    total = empty_counts(num_classes)
    seen = set()
    flat = []
    for ids, part in zip(id_lists, shard_counts):
        if len(ids) != len(set(ids)):
            raise RuntimeError("duplicate image ids inside a shard")
        overlap = seen.intersection(ids)
        if overlap:
            sample = sorted(overlap)[:5]
            raise RuntimeError(f"duplicate image ids across shards: {sample}")
        seen.update(ids)
        flat.extend(ids)
        total = add_counts(total, part)
    if len(flat) != len(expected_ids) or seen != set(expected_ids):
        missing = len(set(expected_ids) - seen)
        extra = len(seen - set(expected_ids))
        raise RuntimeError(
            f"coverage {len(seen)} unique of {len(expected_ids)} images, missing {missing}, extra {extra}"
        )
    return total


def summed_shard_counts(run_dir: Path, expected_ids, shard_count: int, num_classes: int):
    """Load every shard file for this shard count. counts.npz is not a shard."""
    bounds = assign_shards(len(expected_ids), shard_count)
    id_lists = []
    parts = []
    for shard_index, (start, stop) in enumerate(bounds):
        expected = list(expected_ids[start:stop])
        path = counts_path(run_dir, shard_index, shard_count)
        if not path.is_file():
            raise RuntimeError(f"missing shard counts {path}")
        done, part = _load_state(path, num_classes)
        ids = list(done.get("ids", []))
        if len(ids) != len(expected) or set(ids) != set(expected):
            raise RuntimeError(
                f"shard {shard_index} covers {len(set(ids))} of {len(expected)} images in {path.name}"
            )
        id_lists.append(ids)
        parts.append(part)
    return merge_counts(id_lists, parts, list(expected_ids), num_classes)


def predict_map(scores: torch.Tensor, label_shape: tuple[int, int]) -> np.ndarray:
    if scores.ndim != 4 or scores.shape[0] != 1:
        raise RuntimeError(f"scores shape {tuple(scores.shape)}")
    if tuple(scores.shape[-2:]) != label_shape:
        scores = F.interpolate(scores.float(), size=label_shape, mode="bilinear", align_corners=False)
    return scores.argmax(dim=1)[0].detach().cpu().numpy().astype(np.int64)


def run_experiment(group: str, index: int, device: str = "cuda", shard_index: int | None = None, shard_count: int | None = None):
    spec = experiment_for(group, index)
    from .adapters import load_segmentor

    if (shard_index is None) ^ (shard_count is None):
        raise RuntimeError("shard index and shard count must be set together")
    sharded = shard_index is not None
    experiment_id = spec["experiment_id"]
    run_dir = RUNS / experiment_id
    run_dir.mkdir(parents=True, exist_ok=True)
    condition = spec["condition"] if spec["condition"] not in {"", "aggregate"} else ""
    samples = list_samples(spec["dataset"], condition)
    if sharded:
        bounds = assign_shards(len(samples), int(shard_count))
        start, stop = bounds[int(shard_index)]
        selected = samples[start:stop]
        state_path = counts_path(run_dir, int(shard_index), int(shard_count))
    else:
        start, stop = 0, len(samples)
        selected = samples
        state_path = counts_path(run_dir)
    started = {
        "experiment_id": experiment_id,
        "model": spec["model"],
        "checkpoint": spec["checkpoint"],
        "dataset": spec["dataset"],
        "setting": spec["setting"],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "hostname": os.uname().nodename,
    }
    if sharded:
        started.update(
            {
                "shard_index": int(shard_index),
                "shard_count": int(shard_count),
                "shard_start": start,
                "shard_stop": stop,
                "shard_images": len(selected),
                "counts": str(state_path),
            }
        )
    print(json.dumps(started), flush=True)
    num_classes = int(spec["num_classes"])
    if len(class_names(spec["dataset"])) != num_classes:
        raise RuntimeError("class count does not match the manifest")
    segmentor = load_segmentor(spec, device)
    segmentor.freeze()
    done, counts = _load_state(state_path, num_classes)
    image_ids = list(done.get("ids", []))
    selected_ids = {sample.image_id for sample in selected}
    foreign = [image_id for image_id in image_ids if image_id not in selected_ids]
    if foreign:
        raise RuntimeError(f"{experiment_id} state {state_path.name} has ids outside this shard: {foreign[:5]}")
    seen = set(image_ids)
    ranges = []
    for sample in selected:
        if sample.image_id in seen:
            continue
        _original, image, label = load_sample(sample)
        if spec["evaluation_type"] == "corruption":
            image = apply_corruption(image, spec["corruption"], sample.image_id)
        tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float().to(device)
        if not ranges:
            ranges.append(_range_record("benchmark_rgb", tensor))
        if spec["evaluation_type"] == "adversarial":
            tensor, scores = attack_image(
                segmentor.scores,
                tensor,
                torch.from_numpy(label).unsqueeze(0).to(device),
                spec["attack"],
                spec["norm"],
                experiment_id,
                sample.image_id,
            )
        else:
            with torch.no_grad():
                scores = segmentor.scores(tensor)
        prediction = predict_map(scores, label.shape)
        part = intersect_and_union(prediction, label, num_classes, IGNORE_INDEX)
        counts = add_counts(counts, part)
        image_ids.append(sample.image_id)
        seen.add(sample.image_id)
        _save_state(state_path, image_ids, counts)
    if len(image_ids) != len(selected) or set(image_ids) != selected_ids:
        raise RuntimeError(f"{experiment_id} coverage {len(set(image_ids))} of {len(selected)}")
    if sharded:
        # The merge step is the only writer of metrics.json. A shard that finishes
        # its slice must not publish a dataset-level metric.
        _atomic_write(ranges_path(run_dir, int(shard_index), int(shard_count)), json.dumps(ranges, indent=2).encode())
        print(
            json.dumps(
                {
                    "experiment_id": experiment_id,
                    "status": "shard_complete",
                    "shard_index": int(shard_index),
                    "shard_count": int(shard_count),
                    "image_count": len(image_ids),
                }
            ),
            flush=True,
        )
        return {
            "experiment_id": experiment_id,
            "completion_status": "shard_complete",
            "shard_index": int(shard_index),
            "shard_count": int(shard_count),
            "image_count": len(image_ids),
        }
    result = _finalize(spec, run_dir, counts, len(samples), ranges)
    print(json.dumps({"experiment_id": experiment_id, "status": "complete", "mIoU": result["mIoU"]}), flush=True)
    return result


def merge_experiment(group: str, index: int, shard_count: int):
    """Sum shard counts and write metrics.json. Fails unless coverage is exact."""
    spec = experiment_for(group, index)
    experiment_id = spec["experiment_id"]
    run_dir = RUNS / experiment_id
    condition = spec["condition"] if spec["condition"] not in {"", "aggregate"} else ""
    samples = list_samples(spec["dataset"], condition)
    num_classes = int(spec["num_classes"])
    if len(class_names(spec["dataset"])) != num_classes:
        raise RuntimeError("class count does not match the manifest")
    expected_ids = [sample.image_id for sample in samples]
    # counts.npz may hold a few images from the unsharded attempt. Those images
    # are recomputed by the shard that owns them. Adding the old file would
    # double-count them, so the merge reads only counts.shard*of*.npz.
    legacy = run_dir / "counts.npz"
    if legacy.exists():
        print(
            json.dumps({"experiment_id": experiment_id, "ignored_legacy_counts": str(legacy)}),
            flush=True,
        )
    counts = summed_shard_counts(run_dir, expected_ids, int(shard_count), num_classes)
    ranges = []
    for shard_index in range(int(shard_count)):
        path = ranges_path(run_dir, shard_index, int(shard_count))
        if path.is_file():
            payload = json.loads(path.read_text())
            if not isinstance(payload, list):
                raise RuntimeError(f"{path} is not a range list")
            ranges.extend(payload)
    result = _finalize(spec, run_dir, counts, len(samples), ranges)
    print(
        json.dumps(
            {
                "experiment_id": experiment_id,
                "status": "complete",
                "mIoU": result["mIoU"],
                "image_count": len(samples),
                "shard_count": int(shard_count),
            }
        ),
        flush=True,
    )
    return result


def _finalize(spec, run_dir: Path, counts, image_count: int, ranges):
    metrics = metrics_from_counts(*counts)
    result = {
        "experiment_id": spec["experiment_id"],
        "model": spec["model"],
        "variant": spec["variant"],
        "backbone": spec["backbone"],
        "checkpoint": spec["checkpoint"],
        "dataset": spec["dataset"],
        "split": spec["split"],
        "evaluation_type": spec["evaluation_type"],
        "setting": spec["setting"],
        "attack": spec["attack"],
        "corruption": spec["corruption"],
        "severity": spec["severity"],
        "norm": spec["norm"],
        "epsilon": spec["epsilon"],
        "alpha": spec["alpha"],
        "iterations": spec["iterations"] if spec["evaluation_type"] == "adversarial" else "",
        "image_count": image_count,
        "evaluated_class_count": int(spec["num_classes"]),
        "mIoU": metrics["summary"]["mIoU"],
        "mAcc": metrics["summary"]["mAcc"],
        "aAcc": metrics["summary"]["aAcc"],
        "completion_status": "complete",
        "output_location": str(run_dir),
        "implementation_revision": git_revision(),
        "attack_iterations_configured": ITERATIONS if spec["evaluation_type"] == "adversarial" else "",
    }
    if spec["setting"] == "aggregate":
        _verify_aggregate(spec, counts, metrics)
    _atomic_write(run_dir / "metrics.json", json.dumps(result, indent=2).encode())
    _atomic_write(run_dir / "ranges.json", json.dumps(ranges, indent=2).encode())
    return result


def _range_record(stage, tensor):
    return {
        "stage": stage,
        "dtype": str(tensor.dtype),
        "min": float(tensor.min()),
        "max": float(tensor.max()),
        "shape": list(tensor.shape),
        "channel_order": "RGB",
    }


def _verify_aggregate(spec, counts, metrics):
    """Recompute the pooled counts from the four condition runs when they exist."""
    parts = []
    for condition in ("fog", "night", "rain", "snow"):
        path = RUNS / f"{spec['model_key']}__acdc__{condition}" / "counts.npz"
        if not path.exists():
            return
        state = np.load(path)
        parts.append(tuple(state[name] for name in ("intersect", "union", "pred", "label")))
    rebuilt = empty_counts(int(spec["num_classes"]))
    for part in parts:
        rebuilt = add_counts(rebuilt, part)
    if not all(np.array_equal(a, b) for a, b in zip(counts, rebuilt)):
        # Condition jobs and the aggregate job both count pixels. They must agree.
        # A mismatch means an image was repeated, omitted, or scored with a different map.
        difference = [float(np.max(np.abs(a - b))) for a, b in zip(counts, rebuilt)]
        raise RuntimeError(f"ACDC aggregate does not match summed condition counts: {difference}")
    rebuilt_metrics = metrics_from_counts(*rebuilt)
    if rebuilt_metrics["summary"] != metrics["summary"]:
        raise RuntimeError("ACDC aggregate summary disagrees with the summed counts")
