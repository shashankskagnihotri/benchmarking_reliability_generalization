"""CAT-Seg (L) adapter.

The official config is configs/vitl_336.yaml: CLIP ViT-L/14@336px and the
single prompt "A photo of a {} in the scene". Scores are the pre-sigmoid
class logits, one channel per dataset class, resized to the input image.
Sliding-window inference is not used because that path disables gradients.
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
CATSEG_ROOT = ROOT / "semantic_segmentation" / "third_party" / "CAT-Seg"
CONFIG = CATSEG_ROOT / "configs" / "vitl_336.yaml"
CHECKPOINT = ROOT / "semantic_segmentation" / "checkpoints" / "vlseg" / "catseg_l_model_large.pth"
CLASS_DIR = ROOT / "results" / "vision_language_semseg" / "prompts"


def _json_matches(path: Path, nouns: list) -> bool:
    try:
        return json.loads(path.read_text()) == nouns
    except (OSError, json.JSONDecodeError):
        return False


class CATSegSegmentor:
    def __init__(self, spec, device):
        sys.path.insert(0, str(CATSEG_ROOT))
        from detectron2.checkpoint import DetectionCheckpointer
        from detectron2.config import get_cfg
        from detectron2.projects.deeplab import add_deeplab_config
        from cat_seg import add_cat_seg_config

        nouns = list(prompt_nouns(spec["dataset"]))
        CLASS_DIR.mkdir(parents=True, exist_ok=True)
        class_json = CLASS_DIR / f"catseg_{spec['dataset']}.json"
        # Several jobs share this file. A direct write truncates it, and a
        # concurrent reader then sees an empty document.
        if not _json_matches(class_json, nouns):
            temporary = class_json.with_name(f"{class_json.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(nouns))
            temporary.replace(class_json)

        cfg = get_cfg()
        add_deeplab_config(cfg)
        add_cat_seg_config(cfg)
        cfg.merge_from_file(str(CONFIG))
        cfg.MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON = str(class_json)
        cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON = str(class_json)
        cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = len(nouns)
        cfg.MODEL.WEIGHTS = str(CHECKPOINT)
        cfg.freeze()

        from cat_seg.cat_seg_model import CATSeg

        model = CATSeg(cfg)
        DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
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
        resized = F.interpolate(clip_images, size=self.model.clip_resolution, mode="bilinear", align_corners=False)
        self.model.layers = []
        clip_features = self.model.sem_seg_head.predictor.clip_model.encode_image(resized, dense=True)
        image_features = clip_features[:, 1:, :]
        from einops import rearrange

        res3 = rearrange(image_features, "B (H W) C -> B C H W", H=24)
        res4 = rearrange(self.model.layers[0][1:, :, :], "(H W) B C -> B C H W", H=24)
        res5 = rearrange(self.model.layers[1][1:, :, :], "(H W) B C -> B C H W", H=24)
        res4 = self.model.upsample1(res4)
        res5 = self.model.upsample2(res5)
        features = {"res5": res5, "res4": res4, "res3": res3}
        logits = self.model.sem_seg_head(clip_features, features)
        if logits.shape[1] != self.num_classes:
            raise RuntimeError(f"CAT-Seg returned {logits.shape[1]} classes, expected {self.num_classes}")
        if logits.shape[-2:] != (height, width):
            logits = F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
        return logits
