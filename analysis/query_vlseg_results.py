#!/usr/bin/env python3
"""Query the stored RGB-text scores, or refresh them from a local run.

The 258 evaluations are stored in
results/vision_language_semseg/evaluations.csv. Pixel counts stay under
results/vision_language_semseg/runs/ and are not part of the git release.

    python analysis/query_vlseg_results.py

prints the six-model summary from that CSV. No GPU and no extra packages.

    python analysis/query_vlseg_results.py --from-runs

reads each runs/<experiment_id>/metrics.json, checks the image counts, and
rewrites evaluations.csv and model_summary.csv. Use it after the Slurm jobs
finish.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VLSEG = ROOT / "results" / "vision_language_semseg"
RUNS = VLSEG / "runs"
EVALUATIONS = VLSEG / "evaluations.csv"
SUMMARY = VLSEG / "model_summary.csv"

CORRUPTIONS = [
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
]
LINF = ["PGD_Linf", "SegPGD_Linf", "CosPGD_Linf"]
L2 = ["PGD_L2", "SegPGD_L2", "CosPGD_L2"]
ACDC_COUNTS = {"fog": 100, "night": 106, "rain": 100, "snow": 100, "aggregate": 406}
# Inference parameters, nn.Parameter elements, buffers excluded.
# Sources are recorded in docs/vision_language_semseg.md.
PARAMETERS = {
    "san": 436_674_995,
    "catseg": 433_726_946,
    "sed": 353_245_773,
    "fcclip": 312_438_098,
    "maftp": 375_371_906,
    "sam3": 840_509_750,
}
COLUMNS = [
    "experiment_id",
    "model",
    "variant",
    "backbone",
    "checkpoint",
    "dataset",
    "split",
    "evaluation_type",
    "setting",
    "attack",
    "corruption",
    "severity",
    "norm",
    "epsilon",
    "alpha",
    "iterations",
    "image_count",
    "evaluated_class_count",
    "mIoU",
    "mAcc",
    "aAcc",
    "completion_status",
    "output_location",
    "implementation_revision",
]
SUMMARY_COLUMNS = [
    "model_key",
    "model",
    "backbone",
    "variant",
    "parameters",
    "ade_clean",
    "rem_linf",
    "rem_linf_attack",
    "rem_l2",
    "rem_l2_attack",
    "gam_ade",
    "gam_ade_corruption",
    "cs_clean",
    "gam_cs",
    "gam_cs_corruption",
    "acdc",
]


def expected_count(dataset: str, setting: str) -> int:
    if dataset == "ade20k":
        return 2000
    if dataset == "cityscapes":
        return 500
    if dataset == "acdc":
        return ACDC_COUNTS[setting]
    raise KeyError(dataset)


def manifest_rows():
    sys.path.insert(0, str(ROOT / "semantic_segmentation"))
    from semsegbench.vlseg.manifest import load_manifest

    return load_manifest(VLSEG / "experiment_manifest.csv")


def _cell(row, name):
    value = row.get(name, "")
    if value is None:
        return ""
    return value


def row_from_metrics(spec, data):
    experiment_id = spec["experiment_id"]
    count = int(data["image_count"])
    want = expected_count(spec["dataset"], spec["setting"])
    if data.get("completion_status") != "complete" or count != want:
        raise RuntimeError(f"{experiment_id} is {data.get('completion_status')} with {count} images, expected {want}")
    relative = f"results/vision_language_semseg/runs/{experiment_id}"
    out = {column: _cell(data, column) for column in COLUMNS}
    out["experiment_id"] = experiment_id
    out["output_location"] = relative
    out["image_count"] = count
    for name in ("mIoU", "mAcc", "aAcc"):
        out[name] = data[name]
    return out


def export_from_runs():
    specs = manifest_rows()
    rows = []
    for spec in specs:
        path = RUNS / spec["experiment_id"] / "metrics.json"
        if not path.is_file():
            raise RuntimeError(f"missing {path}")
        rows.append(row_from_metrics(spec, json.loads(path.read_text())))
    write_evaluations(rows)
    summary = build_summary(rows, specs)
    write_summary(summary)
    return rows, summary


def write_evaluations(rows):
    with EVALUATIONS.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(summary):
    with SUMMARY.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summary)


def load_evaluations():
    with EVALUATIONS.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    specs = manifest_rows()
    if len(rows) != 258 or len(specs) != 258:
        raise RuntimeError(f"expected 258 evaluations, found {len(rows)} rows and {len(specs)} manifest entries")
    by_id = {row["experiment_id"]: row for row in rows}
    if len(by_id) != 258:
        raise RuntimeError("duplicate experiment ids in evaluations.csv")
    ordered = []
    for spec in specs:
        row = by_id.get(spec["experiment_id"])
        if row is None:
            raise RuntimeError(f"evaluations.csv is missing {spec['experiment_id']}")
        want = expected_count(spec["dataset"], spec["setting"])
        if row["completion_status"] != "complete" or int(row["image_count"]) != want:
            raise RuntimeError(f"{spec['experiment_id']} is not a complete {want}-image run")
        ordered.append(row)
    return ordered, specs


def _score(rows, model, dataset, setting):
    matches = [
        row for row in rows
        if row["model"] == model and row["dataset"] == dataset and row["setting"] == setting
    ]
    if len(matches) != 1:
        raise RuntimeError(f"{model} {dataset} {setting} matched {len(matches)} rows")
    return float(matches[0]["mIoU"])


def _minimum(rows, model, dataset, settings):
    scores = {setting: _score(rows, model, dataset, setting) for setting in settings}
    name = min(scores, key=scores.get)
    return scores[name], name


def build_summary(rows, specs):
    order = []
    seen = set()
    for spec in specs:
        if spec["model_key"] not in seen:
            order.append(spec)
            seen.add(spec["model_key"])
    summary = []
    for spec in order:
        model = spec["model"]
        rem_linf, rem_linf_attack = _minimum(rows, model, "ade20k", LINF)
        rem_l2, rem_l2_attack = _minimum(rows, model, "ade20k", L2)
        gam_ade, gam_ade_name = _minimum(rows, model, "ade20k", CORRUPTIONS)
        gam_cs, gam_cs_name = _minimum(rows, model, "cityscapes", CORRUPTIONS)
        summary.append(
            {
                "model_key": spec["model_key"],
                "model": model,
                "backbone": spec["backbone"],
                "variant": spec["variant"],
                "parameters": str(PARAMETERS[spec["model_key"]]),
                "ade_clean": _fmt(_score(rows, model, "ade20k", "clean")),
                "rem_linf": _fmt(rem_linf),
                "rem_linf_attack": rem_linf_attack,
                "rem_l2": _fmt(rem_l2),
                "rem_l2_attack": rem_l2_attack,
                "gam_ade": _fmt(gam_ade),
                "gam_ade_corruption": gam_ade_name,
                "cs_clean": _fmt(_score(rows, model, "cityscapes", "clean")),
                "gam_cs": _fmt(gam_cs),
                "gam_cs_corruption": gam_cs_name,
                "acdc": _fmt(_score(rows, model, "acdc", "aggregate")),
            }
        )
    return summary


def _fmt(value):
    return f"{float(value):.2f}"


def print_summary(summary):
    headers = ["Model", "ADE clean", "ReM inf", "ReM L2", "ADE GAM", "CS clean", "CS GAM", "ACDC"]
    keys = ["model", "ade_clean", "rem_linf", "rem_l2", "gam_ade", "cs_clean", "gam_cs", "acdc"]
    widths = [max(len(header), *(len(str(row[key])) for row in summary)) for header, key in zip(headers, keys)]
    line = "  ".join(header.ljust(width) for header, width in zip(headers, widths))
    print(line)
    print("  ".join("-" * width for width in widths))
    for row in summary:
        print("  ".join(str(row[key]).ljust(width) for key, width in zip(keys, widths)))
    print(f"{len(summary)} models, 258 complete evaluations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-runs",
        action="store_true",
        help="rebuild the CSVs from results/vision_language_semseg/runs/*/metrics.json",
    )
    args = parser.parse_args()
    if args.from_runs:
        rows, summary = export_from_runs()
        print(f"wrote {EVALUATIONS.relative_to(ROOT)}")
        print(f"wrote {SUMMARY.relative_to(ROOT)}")
    else:
        rows, specs = load_evaluations()
        summary = build_summary(rows, specs)
        stored = list(csv.DictReader(SUMMARY.open()))
        if stored != summary:
            raise RuntimeError("model_summary.csv does not match evaluations.csv; rerun with --from-runs")
    print_summary(summary)


if __name__ == "__main__":
    main()
