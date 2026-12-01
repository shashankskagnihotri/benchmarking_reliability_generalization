# SemSegBench and DetecBench

Code and released results for [Benchmarking Reliability and Generalization Beyond Classification](https://arxiv.org/abs/2505.18015).

SemSegBench evaluates semantic segmentation. DetecBench evaluates object detection. Both report clean performance, worst-case performance under attack (ReM), and worst-case performance under common corruptions (GAM).

The release contains 76 segmentation checkpoints, 63 detectors, and 5,780 evaluations: 1,734 segmentation and 4,046 detection. An RGB-text extension with 6 models and 258 evaluations is separate from that count. It is described at the end of this page.

```bash
git clone --recursive https://github.com/shashankskagnihotri/benchmarking_reliability_generalization.git
cd benchmarking_reliability_generalization
```

## Find a result that is already computed

The scores are in this repository. Opening the CSV does not run a model.

Segmentation mIoU is in percent.

| File | Contents |
| --- | --- |
| [results/semseg_evaluations.csv](results/semseg_evaluations.csv) | 1,734 segmentation evaluations |
| [results/semseg_model_summary.csv](results/semseg_model_summary.csv) | Clean mIoU, ReM, GAM, and parameter count for each checkpoint |
| [results/model_provenance.csv](results/model_provenance.csv) | Config, checkpoint URL, and training settings |
| [semantic_segmentation/SUPPORTED_MODELS.md](semantic_segmentation/SUPPORTED_MODELS.md) | The 76 checkpoints, including crop size |

Detection mAP in the CSV is the fraction printed by MMDetection. Multiply by 100 for the percentages in Table 2 of the paper: DINO with Swin-L is `0.583` here and 58.3% in the table.

| File | Contents |
| --- | --- |
| [results/detection_evaluations.csv](results/detection_evaluations.csv) | MS-COCO evaluations |
| [results/detection_voc_evaluations.csv](results/detection_voc_evaluations.csv) | PASCAL VOC evaluations |
| [results/detection_model_summary.csv](results/detection_model_summary.csv) | Clean mAP, ReM, GAM, and parameter count for each detector |
| [results/evaluation_manifest.csv](results/evaluation_manifest.csv) | All 5,780 evaluations, with the config and the checkpoint for each row |

Appendix G also loads one stored segmentation result through `evaluate`. From `semantic_segmentation/`:

```python
from semsegbench.evals import evaluate

model, results = evaluate(
    model_name='upernet',
    backbone='InterImage-H',
    dataset='ADE20k',
    retrieve_existing=True,
    threat_config='configs/threat/adv_attacks.yml',
)
```

`retrieve_existing=True` returns the stored scores when that evaluation is one we released, and runs the evaluation otherwise. `retrieve_existing=False` runs the evaluation even when the scores are already stored. The function also returns the model, so this call still needs the SemSegBench install and the checkpoint. The CSV does not.

`configs/threat/adv_attacks.yml` is PGD for 20 iterations, epsilon 8, alpha 0.01, Linf. `configs/threat/2d_corruptions.yml` is the 15 corruptions at severity 3 and returns aAcc, mIoU, and mAcc for each corruption. `configs/threat/acdc.yml` is one ACDC condition. The released ACDC rows are Cityscapes models. `ADE20k` and `InterImage-H` are accepted as written. This triplet is one checkpoint, UPerNet InternImage-H, crop 896×896. If an architecture, backbone, and dataset have two crops, pass `crop_size`, for example `512x1024`. The crop is part of `model_id`.

DetecBench's `evaluate` reads the same tables when the call matches a released attack. The folder name is the `model_id`. The dataset is the one stored for that model, and a config in the folder has to name the same dataset. The released budget is untargeted `norm="inf"`, `epsilon=8`, `alpha=2.55`, on images in `[0, 255]`. `random_start=True` is PGD. BIM is `random_start=False`. `steps` selects the stored iteration, from 1 to 20. Any other epsilon, step, norm, or target runs the model. The Appendix N call for `models/DINO_Swin-L` returns PGD at 20 iterations, mAP `0.521`.

## Run an evaluation

### SemSegBench

Install from [semantic_segmentation/README.md](semantic_segmentation/README.md): Python 3.10, `bash install.sh`, then `pip install -e .` inside `semantic_segmentation/`. Dataset layouts are in that file.

Public segmentation checkpoints, from the repository root:

```bash
python object_detection/download_models.py --list
python object_detection/download_models.py
```

`--list` prints each destination and does not download. Files go to `semantic_segmentation/checkpoints/<architecture>/`.

To run the Appendix G attack instead of reading the stored score, use the same call with `retrieve_existing=False`. Run it from `semantic_segmentation/`. Results are written under `work_dirs/`.

Corruptions, also from `semantic_segmentation/`:

```python
from semsegbench.evals import evaluate

model, results = evaluate(
    model_name='upernet',
    backbone='InterImage-H',
    dataset='ADE20k',
    retrieve_existing=True,
    threat_config='configs/threat/2d_corruptions.yml',
)
```

The YAML fields are `threat_model`, `iterations`, `epsilon`, `alpha`, and `lp_norm` for an attack, and `threat_model` plus `severity` for corruptions. Attacks are `PGD`, `SegPGD`, and `CosPGD`. Norms are `Linf` and `L2`.

### DetecBench

Install from [object_detection/README.md](object_detection/README.md). Clone MMDetection into `object_detection/mmdetection`. COCO and PASCAL VOC are downloaded with `mmdetection/tools/misc/download_dataset.py`.

A detector is a folder with one `.py` config and one `.pth` checkpoint. `evaluate` uses the first of each. The dataset and the data root are whatever that config says. Logs go to `log_dir`.

Appendix N:

```python
from detecbench import attacks, evaluate

pgd = attacks.PGD(
    epsilon=8,
    alpha=2.55,
    steps=20,
    norm="inf",
    target=False,
    random_start=True,
)

evaluate(
    task=pgd,
    model_folder="./models/DINO_Swin-L",
    log_dir="./logs",
    wandb_project=None,
    wandb_entity=None,
)
```

`epsilon=8` and `alpha=2.55` are pixel units on images in `[0, 255]`. That is epsilon 8/255 and step size 0.01 on a normalized image. `random_start=True` is PGD. BIM is `attacks.BIM` with the same budget and no random start.

```python
from detecbench import corruptions, evaluate

cc_contrast = corruptions.CommonCorruption(
    name="contrast",
    severity=3,
)

evaluate(
    task=cc_contrast,
    model_folder="./models/RetinaNet_R-101-FPN",
    log_dir="./logs",
    wandb_project=None,
    wandb_entity=None,
)
```

`name="all"` runs every 2D corruption at that severity. For 3D:

```python
cc3d_near_focus = corruptions.CommonCorruption3d(
    name="near_focus",
    severity=3,
)
```

`name="all"` on `CommonCorruption3d` runs `color_quant`, `far_focus`, `fog_3d`, `iso_noise`, `low_light`, `near_focus`, `xy_motion_blur`, and `z_motion_blur`. The corrupted images have to already be on disk, in the layout in the DetecBench README.

Appendix M loads the detector and does not evaluate it:

```python
from detecbench import load_model

model = load_model(model_folder="models/DINO_Swin-L")
```

## Reproduce the tables and figures

```bash
python analysis/reproduce_results.py
```

This reads the stored result tables and rewrites the manifest, the summaries, and the figures under `results/`. It does not train a model or run an attack. The standard library is enough.

That script is not a substitute for `evaluate`. `evaluate` is how an experiment is run. `reproduce_results.py` only rebuilds the tables from results that are already stored.

## Use your own model

SemSegBench finds a config under `semantic_segmentation/configs/<architecture>/` or `semantic_segmentation/mmsegmentation/configs/<architecture>/`, and a checkpoint under `semantic_segmentation/checkpoints/<architecture>/`. The checkpoint filename has to contain the backbone, the dataset, and the crop. Call `evaluate` with those three names. If the triplet is not in the release, the call runs the evaluation. There is no stored row to return.

DetecBench takes `models/<your_model>/` with one `.py` and one `.pth`. Pass that folder as `model_folder`. The config decides the dataset.

## More documentation

- [SemSegBench installation and data](semantic_segmentation/README.md)
- [DetecBench installation, attacks, and corruptions](object_detection/README.md)
- [Checkpoint provenance, including the models trained for this paper](docs/model_provenance.md)
- [What each result column means](docs/results.md)

## RGB-text segmentation

SAN, CAT-Seg, SED, FC-CLIP, MAFT+, and SAM 3. 258 evaluations on ADE20K, Cityscapes, and ACDC. These rows are not in `results/semseg_evaluations.csv`.

The scores are [results/vision_language_semseg/evaluations.csv](results/vision_language_semseg/evaluations.csv). The per-model summary is [results/vision_language_semseg/model_summary.csv](results/vision_language_semseg/model_summary.csv).

```bash
python analysis/query_vlseg_results.py
```

This checks the 258 rows and prints clean mIoU, ReM, GAM, and ACDC. It uses the standard library and does not run a model. The prompts, attack budgets, and Slurm commands are in [docs/vision_language_semseg.md](docs/vision_language_semseg.md).
