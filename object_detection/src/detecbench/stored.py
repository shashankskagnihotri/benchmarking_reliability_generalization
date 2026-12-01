"""Released DetecBench attack scores.

The MS-COCO attack table is one budget: untargeted, norm ``inf``, epsilon 8 and
step 2.55 on images in ``[0, 255]``. That is epsilon 8/255 and step 0.01 on a
normalized image. ``random_start=True`` is PGD. BIM, and PGD with
``random_start=False``, are the BIM columns. The iteration count selects
``pgd_1`` through ``pgd_20`` or ``bim_1`` through ``bim_20``.
"""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TABLES = (
    ROOT / "results" / "detection_evaluations.csv",
    ROOT / "results" / "detection_voc_evaluations.csv",
)

RECORDED_EPSILON = 8.0
RECORDED_ALPHA = 2.55
RECORDED_NORM = "inf"

_DATASETS = {
    "CocoDataset": "MS-COCO",
    "VOCDataset": "Pascal VOC",
}


def stored_attack(task, model_folder: str):
    """Return the released mAP when this call is one stored attack row."""
    setting = _setting(task)
    if setting is None:
        return None
    model_id = Path(model_folder).name
    if not model_id:
        return None
    row = _row(model_id, setting)
    if row is None:
        return None
    config_dataset = _dataset_in_folder(model_folder)
    if config_dataset is not None and config_dataset != row["dataset"]:
        return None
    iterations = row["iterations"]
    return {
        "mAP": float(row["mAP"]),
        "model_id": row["model_id"],
        "dataset": row["dataset"],
        "attack": row["attack_or_corruption"],
        "iterations": int(iterations) if iterations else None,
        "epsilon": RECORDED_EPSILON,
        "alpha": RECORDED_ALPHA,
        "norm": RECORDED_NORM,
        "result_file": row["result_file"],
    }


def _setting(task):
    if not _recorded_budget(task):
        return None
    kind = type(task).__name__
    if kind == "FGSM":
        return "fgsm"
    if kind not in ("PGD", "BIM"):
        return None
    steps = getattr(task, "steps", None)
    if isinstance(steps, bool) or not isinstance(steps, (int, float)):
        return None
    if int(steps) != steps or not 1 <= int(steps) <= 20:
        return None
    steps = int(steps)
    if kind == "BIM" or not getattr(task, "random_start", False):
        return f"bim_{steps}"
    return f"pgd_{steps}"


def _recorded_budget(task) -> bool:
    try:
        epsilon = float(task.epsilon)
        alpha = float(task.alpha)
    except (AttributeError, TypeError, ValueError):
        return False
    if abs(epsilon - RECORDED_EPSILON) > 1e-6 or abs(alpha - RECORDED_ALPHA) > 1e-6:
        return False
    if getattr(task, "norm", None) != RECORDED_NORM:
        return False
    # target=0 is a targeted class. Only an explicit non-targeted attack matches.
    return getattr(task, "target", False) is False


def _row(model_id: str, setting: str):
    hits = []
    for path in TABLES:
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["evaluation_type"] != "attack":
                    continue
                if row["model_id"] == model_id and row["attack_or_corruption"] == setting:
                    hits.append(row)
    if len(hits) != 1:
        return None
    return hits[0]


def _dataset_in_folder(model_folder: str):
    """Dataset named by the config evaluate would load, if the file states one."""
    folder = Path(model_folder)
    if not folder.is_dir():
        return None
    configs = [name for name in os.listdir(folder) if name.endswith(".py")]
    if not configs:
        return None
    text = (folder / configs[0]).read_text(errors="ignore")
    found = set(re.findall(r"dataset_type\s*=\s*['\"](CocoDataset|VOCDataset)['\"]", text))
    if len(found) != 1:
        return None if not found else "ambiguous"
    return _DATASETS[found.pop()]
