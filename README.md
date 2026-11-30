# SemSegBench and DetecBench

Benchmarking reliability and generalization for semantic segmentation and object detection.

Paper: [arXiv:2505.18015](https://arxiv.org/abs/2505.18015)

The release records 76 semantic segmentation checkpoints, 63 object detectors, and 5,780 evaluations: 1,734 segmentation and 4,046 object detection. A separate RGB-text extension adds six open-vocabulary segmentors and 258 evaluations. It does not change the 5,780 published rows.

```bibtex
@article{agnihotri2025semsegbench,
  title={SEMSEGBENCH \& DETECBENCH: Benchmarking Reliability and Generalization Beyond Classification},
  author={Agnihotri, Shashank and Schader, David and Jakubassa, Jonas and Sharei, Nico and Kral, Simon and Weber, Ruben and Keuper, Margret and others},
  journal={arXiv preprint arXiv:2505.18015},
  year={2025}
}
```

```bash
git clone --recursive https://github.com/shashankskagnihotri/benchmarking_reliability_generalization.git
cd benchmarking_reliability_generalization
```

`--recursive` checks out `object_detection/3DCommonCorruptions`. DetecBench also uses MMDetection:

```bash
git clone https://github.com/jjakubassa/mmdetection.git object_detection/mmdetection
```

## Map

| | |
| --- | --- |
| [SemSegBench](semantic_segmentation/README.md) | Install, data layout, `evaluate` |
| [DetecBench](object_detection/README.md) | Install, attacks, corruptions |
| [Models](semantic_segmentation/SUPPORTED_MODELS.md) | 76 segmentation checkpoints, including crop size |
| [Provenance](docs/model_provenance.md) | 76 segmentation checkpoints and 63 detectors |
| [Models trained for this study](docs/model_provenance.md#models-trained-for-this-study) | The 15 segmentation runs with a training script and config |
| [Author-trained detectors](docs/model_provenance.md#object-detection) | The 10 training configs |
| [Results](docs/results.md) | 5,780 evaluations, and what a row means |
| [Evaluations](results/evaluation_manifest.csv) | 5,780 evaluations |
| [Segmentation scores](results/semseg_evaluations.csv) | 1,734 segmentation evaluations |
| [Detection scores](docs/results.md#result-files) | 4,046 object-detection evaluations |
| [Model summary](results/semseg_model_summary.csv) | Clean mIoU, ReM, GAM, parameter count |
| [RGB-text extension](docs/vision_language_semseg.md) | Six open-vocabulary segmentors and how to rerun them |
| [RGB-text scores](results/vision_language_semseg/evaluations.csv) | 258 complete evaluations |
| [RGB-text summary](results/vision_language_semseg/model_summary.csv) | Clean mIoU, ReM, GAM, parameter count |
| [Detection summary](results/detection_model_summary.csv) | Clean mAP, ReM, GAM, parameter count |

Public segmentation checkpoints:

```bash
python object_detection/download_models.py --list
python object_detection/download_models.py
```

`--list` prints the public segmentation checkpoints. The second command downloads them.

## Reproduce the tables

```bash
python analysis/reproduce_results.py
python analysis/query_vlseg_results.py
```

`reproduce_results.py` reads the stored segmentation and detection tables and rewrites the manifest, summaries, and figures under `results/`. `query_vlseg_results.py` checks the 258 RGB-text rows and prints clean mIoU, ReM, GAM, and ACDC. Neither command needs a GPU or extra packages. Details are in [docs/results.md](docs/results.md).

## Run the RGB-text evaluations

The stored scores are the result of the commands below. Submit them from the repository root. Dataset roots default to this cluster and can be overridden with `VLSEG_ADE_ROOT`, `VLSEG_CITYSCAPES_ROOT`, and `VLSEG_ACDC_ROOT`. The jobs use account `ml-staff`, QoS `walltime5d`, and the conda environments `vlseg_san`, `vlseg_catseg`, `vlseg_sed`, `vlseg_fcclip`, `vlseg_maft`, and `vlseg_sam3`. Third-party checkouts belong in `semantic_segmentation/third_party/` at the revisions in [the model table](results/vision_language_semseg/model_manifest.csv). Checkpoints belong in `semantic_segmentation/checkpoints/vlseg/`.

```bash
sbatch scripts/vision_language_semseg/clean.sbatch
sbatch scripts/vision_language_semseg/adversarial.sbatch
sbatch scripts/vision_language_semseg/corruptions.sbatch
sbatch scripts/vision_language_semseg/acdc.sbatch
```

`adversarial.sbatch` is tasks 0-29: SAN, CAT-Seg, SED, FC-CLIP, and MAFT+. SAM 3 attacks are manifest indices 30-35. Each one is split into eight shards of 250 ADE20K images, then merged:

```bash
sbatch scripts/vision_language_semseg/adversarial_sam3_shards.sbatch 30
sbatch --dependency=afterok:SHARD_JOB scripts/vision_language_semseg/adversarial_sam3_merge.sbatch 30
```

Repeat the pair for indices 31, 32, 33, 34, and 35. After the metrics files exist:

```bash
python analysis/query_vlseg_results.py --from-runs
```

That rewrites `results/vision_language_semseg/evaluations.csv` and `model_summary.csv` from `results/vision_language_semseg/runs/*/metrics.json`. The same summary as this release is what the query prints when those 258 runs are complete. Protocol, prompts, and budgets are in [docs/vision_language_semseg.md](docs/vision_language_semseg.md).
