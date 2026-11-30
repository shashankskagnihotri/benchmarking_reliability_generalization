"""MAFT+ Large semantic adapter.

The checkpoint is maftp_l.pth, the semantic model, not the panoptic one.
CLIP ConvNeXt-L is loaded by the official config and then overwritten by the
checkpoint. Class text is the official synonym ensemble. ACDC uses the
Cityscapes class text. Scores are the log of the official semantic map.
The teacher backbone is not in the checkpoint and is not used at evaluation.
Panoptic and instance inference are not run.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import torch

from ..prompts import class_names
from .fcclip import _encode_text

ROOT = Path(__file__).resolve().parents[4]
MAFT_ROOT = ROOT / "semantic_segmentation" / "third_party" / "MAFT-Plus"
OPS_ROOT = MAFT_ROOT / "maft" / "modeling" / "pixel_decoder" / "ops"
CONFIG = MAFT_ROOT / "configs" / "semantic" / "eval.yaml"
CHECKPOINT = ROOT / "semantic_segmentation" / "checkpoints" / "vlseg" / "maftp_l.pth"
TEST_DATASET = {
    "ade20k": "openvocab_ade20k_panoptic_val",
    "cityscapes": "openvocab_cityscapes_fine_panoptic_val",
    "acdc": "openvocab_cityscapes_fine_panoptic_val",
}


class MAFTSegmentor:
    def __init__(self, spec, device):
        dataset = spec["dataset"]
        if dataset not in TEST_DATASET:
            raise ValueError(dataset)
        nouns = class_names(dataset)
        test_name = TEST_DATASET[dataset]
        sys.path.insert(0, str(OPS_ROOT))
        sys.path.insert(0, str(MAFT_ROOT))
        previous = Path.cwd()
        os.chdir(MAFT_ROOT)
        try:
            from detectron2.checkpoint import DetectionCheckpointer
            from detectron2.config import get_cfg
            from detectron2.data import MetadataCatalog
            from detectron2.projects.deeplab import add_deeplab_config

            import maft
            from maft import add_maskformer2_config, add_fcclip_config

            cfg = get_cfg()
            add_deeplab_config(cfg)
            add_maskformer2_config(cfg)
            add_fcclip_config(cfg)
            cfg.merge_from_file(str(CONFIG))
            cfg.DATASETS.TEST = (test_name,)
            cfg.MODEL.WEIGHTS = str(CHECKPOINT)
            cfg.freeze()

            model = maft.MAFT_Plus(cfg)
            model.panoptic_on = False
            model.instance_on = False
            checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
            if "model" not in checkpoint:
                checkpoint = {"model": checkpoint}
            incompatible = DetectionCheckpointer(model)._load_model(checkpoint)
            missing = [
                key for key in incompatible.missing_keys if not key.startswith("backbone_t.")
            ]
            if missing or incompatible.unexpected_keys or incompatible.incorrect_shapes:
                raise RuntimeError(
                    "MAFT+ checkpoint did not load: "
                    f"missing={missing[:20]} unexpected={list(incompatible.unexpected_keys)[:20]} "
                    f"shapes={list(incompatible.incorrect_shapes)[:10]}"
                )
            test_names = MetadataCatalog.get(test_name).stuff_classes
            if len(test_names) != len(nouns):
                raise RuntimeError(
                    f"MAFT+ metadata has {len(test_names)} classes for {dataset}, expected {len(nouns)}"
                )
        finally:
            os.chdir(previous)

        for backbone in (model.backbone, model.backbone_t):
            backbone.encode_text = types.MethodType(_encode_text, backbone)
        model.eval()
        self.model = model.to(device)
        self.device = device
        self.num_classes = len(nouns)
        self.test_name = test_name
        self.checkpoint_status = {
            "loaded": "maftp_l semantic",
            "clip": "convnext_large_d_320 laion2b",
            "test_dataset": test_name,
        }

    def freeze(self):
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def scores(self, image):
        """image: float RGB in [0, 255], shape [B, 3, H, W]."""
        batch, _, height, width = image.shape
        batched = [
            {
                "image": image[index],
                "height": height,
                "width": width,
                "file_name": f"{index}.png",
                "meta": {"dataname": self.test_name},
            }
            for index in range(batch)
        ]
        outputs = self.model(batched)
        if len(outputs) != batch:
            raise RuntimeError(f"MAFT+ returned {len(outputs)} maps for {batch} images")
        maps = []
        for output in outputs:
            semseg = output["sem_seg"]
            if semseg.shape != (self.num_classes, height, width):
                raise RuntimeError(
                    f"MAFT+ semantic map is {tuple(semseg.shape)}, expected {(self.num_classes, height, width)}"
                )
            maps.append(semseg)
        return torch.log(torch.stack(maps, dim=0).clamp_min(1e-8))
