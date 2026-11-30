"""SED (L) adapter.

The official config is configs/convnextL_768.yaml: OpenCLIP ConvNeXt-L and the
ImageNet prompt ensemble. TEST.FAST_INFERENCE is false, which is SED (L)
rather than SED-fast (L). Scores are the pre-sigmoid class logits. The
sliding-window path is not used because it disables gradients.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from ..prompts import prompt_nouns

ROOT = Path(__file__).resolve().parents[4]
SED_ROOT = ROOT / "semantic_segmentation" / "third_party" / "SED"
CONFIG = SED_ROOT / "configs" / "convnextL_768.yaml"
CHECKPOINT = ROOT / "semantic_segmentation" / "checkpoints" / "vlseg" / "sed_l.pth"
CLASS_DIR = ROOT / "results" / "vision_language_semseg" / "prompts"


def _json_matches(path: Path, nouns: list) -> bool:
    try:
        return json.loads(path.read_text()) == nouns
    except (OSError, json.JSONDecodeError):
        return False


class SEDSegmentor:
    def __init__(self, spec, device):
        sys.path.insert(0, str(SED_ROOT))
        sys.path.insert(0, str(SED_ROOT / "open_clip" / "src"))
        from detectron2.checkpoint import DetectionCheckpointer
        from detectron2.config import get_cfg
        from detectron2.projects.deeplab import add_deeplab_config
        from sed import add_sed_config

        nouns = list(prompt_nouns(spec["dataset"]))
        CLASS_DIR.mkdir(parents=True, exist_ok=True)
        class_json = CLASS_DIR / f"sed_{spec['dataset']}.json"
        if not _json_matches(class_json, nouns):
            temporary = class_json.with_name(f"{class_json.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(nouns))
            temporary.replace(class_json)

        cfg = get_cfg()
        add_deeplab_config(cfg)
        add_sed_config(cfg)
        cfg.merge_from_file(str(CONFIG))
        cfg.MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON = str(class_json)
        cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON = str(class_json)
        cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = len(nouns)
        cfg.TEST.FAST_INFERENCE = False
        cfg.MODEL.WEIGHTS = str(CHECKPOINT)
        cfg.freeze()

        from sed.sed_model import SED

        model = SED(cfg)
        self.checkpoint_status = DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
        model.eval()
        self.model = model.to(device)
        self.device = device
        self.num_classes = len(nouns)

    def freeze(self):
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def scores(self, image):
        """image: float RGB in [0, 255], shape [B, 3, H, W]."""
        _, _, height, width = image.shape
        clip_images = (image - self.model.clip_pixel_mean) / self.model.clip_pixel_std
        clip_images = F.interpolate(clip_images, size=self.model.clip_resolution, mode="bilinear", align_corners=False)
        clip_features = self.model.sem_seg_head.predictor.clip_model.encode_image(clip_images, dense=True)
        guidance = {
            name: clip_features[name].clone().detach()
            for name in ("res2", "res3", "res4", "res5")
        }
        outputs = self.model.sem_seg_head(clip_features["clip_vis_dense"], guidance)
        logits = outputs[0]
        if logits.shape[1] != self.num_classes:
            raise RuntimeError(f"SED returned {logits.shape[1]} classes, expected {self.num_classes}")
        if logits.shape[-2:] != (height, width):
            logits = F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
        return logits
