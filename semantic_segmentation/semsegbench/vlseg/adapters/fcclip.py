"""FC-CLIP adapter for CLIP ResNet-50x16.

The checkpoint is the COCO-panoptic segmentation head. The CLIP ResNet-50x16
backbone is the OpenAI weight named by the official eval config. Class text is
the official synonym ensemble for ADE20K or Cityscapes, not the short dataset
names. ACDC uses the Cityscapes class text. Scores are the log of the official
semantic map, so argmax matches that map and pixel cross-entropy is negative
log-likelihood on it. Panoptic and instance inference are not run.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

from ..prompts import class_names

ROOT = Path(__file__).resolve().parents[4]
FCCLIP_ROOT = ROOT / "semantic_segmentation" / "third_party" / "fc-clip"
OPS_ROOT = FCCLIP_ROOT / "fcclip" / "modeling" / "pixel_decoder" / "ops"
CONFIG = (
    FCCLIP_ROOT
    / "configs"
    / "coco"
    / "panoptic-segmentation"
    / "fcclip"
    / "fcclip_convnext_large_eval_ade20k_r50x16.yaml"
)
CHECKPOINT = ROOT / "semantic_segmentation" / "checkpoints" / "vlseg" / "fcclip_rn50x16.pth"
TEST_DATASET = {
    "ade20k": "openvocab_ade20k_panoptic_val",
    "cityscapes": "openvocab_cityscapes_fine_panoptic_val",
    "acdc": "openvocab_cityscapes_fine_panoptic_val",
}


def _encode_text(self, text, normalize: bool = False):
    """Official FC-CLIP text encode, with the layout this OpenCLIP build expects.

    OpenAI RN50x16 text is a length-77 sequence. Current OpenCLIP runs that
    transformer batch-first, so the sequence stays in the middle dimension.
    Older OpenCLIP expected the sequence in the leading dimension. The
    attention mask is 77 by 77 in both cases.
    """
    cast_dtype = self.clip_model.transformer.get_cast_dtype()
    tokens = self.clip_model.token_embedding(text).to(cast_dtype)
    tokens = tokens + self.clip_model.positional_embedding.to(cast_dtype)
    batch_first = bool(getattr(self.clip_model.transformer, "batch_first", False))
    if not batch_first:
        tokens = tokens.permute(1, 0, 2)
    tokens = self.clip_model.transformer(tokens, attn_mask=self.clip_model.attn_mask)
    if not batch_first:
        tokens = tokens.permute(1, 0, 2)
    tokens = self.clip_model.ln_final(tokens)
    pooled = tokens[torch.arange(tokens.shape[0], device=tokens.device), text.argmax(dim=-1)]
    projection = self.clip_model.text_projection
    if isinstance(projection, torch.nn.Linear):
        pooled = projection(pooled)
    else:
        pooled = pooled @ projection
    return F.normalize(pooled, dim=-1) if normalize else pooled


class FCCLIPSegmentor:
    def __init__(self, spec, device):
        dataset = spec["dataset"]
        if dataset not in TEST_DATASET:
            raise ValueError(dataset)
        nouns = class_names(dataset)
        sys.path.insert(0, str(OPS_ROOT))
        sys.path.insert(0, str(FCCLIP_ROOT))
        previous = Path.cwd()
        os.chdir(FCCLIP_ROOT)
        try:
            from detectron2.checkpoint import DetectionCheckpointer
            from detectron2.config import get_cfg
            from detectron2.data import MetadataCatalog
            from detectron2.projects.deeplab import add_deeplab_config

            import fcclip  # registers datasets, heads, and the CLIP backbone
            from fcclip import add_maskformer2_config, add_fcclip_config

            cfg = get_cfg()
            add_deeplab_config(cfg)
            add_maskformer2_config(cfg)
            add_fcclip_config(cfg)
            cfg.merge_from_file(str(CONFIG))
            cfg.DATASETS.TEST = (TEST_DATASET[dataset],)
            cfg.MODEL.WEIGHTS = str(CHECKPOINT)
            cfg.freeze()

            import open_clip

            original_create = open_clip.create_model_and_transforms

            def create_openai_clip(*args, **kwargs):
                # The OpenAI RN50x16 weights were trained with QuickGELU.
                kwargs.setdefault("force_quick_gelu", True)
                return original_create(*args, **kwargs)

            open_clip.create_model_and_transforms = create_openai_clip
            try:
                model = fcclip.FCCLIP(cfg)
            finally:
                open_clip.create_model_and_transforms = original_create
            # The published config turns panoptic on, which places mask
            # resizing before semantic inference. Keep that order, but do not
            # run the panoptic or instance paths: they threshold masks and
            # read Python scalars.
            model.panoptic_on = False
            model.instance_on = False
            if not model.sem_seg_postprocess_before_inference:
                raise RuntimeError("FC-CLIP semantic resize order does not match the published config")

            checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
            incompatible = DetectionCheckpointer(model)._load_model(checkpoint)
            missing = [
                key for key in incompatible.missing_keys if not key.startswith("backbone.")
            ]
            if missing or incompatible.unexpected_keys or incompatible.incorrect_shapes:
                raise RuntimeError(
                    "FC-CLIP head checkpoint did not load: "
                    f"missing={missing} unexpected={list(incompatible.unexpected_keys)} "
                    f"shapes={list(incompatible.incorrect_shapes)}"
                )
            test_names = MetadataCatalog.get(TEST_DATASET[dataset]).stuff_classes
            if len(test_names) != len(nouns):
                raise RuntimeError(
                    f"FC-CLIP metadata has {len(test_names)} classes for {dataset}, expected {len(nouns)}"
                )
        finally:
            os.chdir(previous)

        # The official backbone forward disables gradients. Attacks need the
        # image gradient, so feature extraction stays on the autograd path.
        # CLIP weights remain frozen.
        backbone = model.backbone

        def _features(images, _backbone=backbone):
            return _backbone.extract_features(images)

        model.backbone.forward = _features
        model.backbone.encode_text = types.MethodType(_encode_text, model.backbone)
        model.eval()
        self.model = model.to(device)
        self.device = device
        self.num_classes = len(nouns)
        self.checkpoint_status = {
            "loaded": "sem_seg_head",
            "clip": "RN50x16 openai",
            "test_dataset": TEST_DATASET[dataset],
        }

    def freeze(self):
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def scores(self, image):
        """image: float RGB in [0, 255], shape [B, 3, H, W]."""
        batch, _, height, width = image.shape
        batched = [
            {"image": image[index], "height": height, "width": width}
            for index in range(batch)
        ]
        outputs = self.model(batched)
        if len(outputs) != batch:
            raise RuntimeError(f"FC-CLIP returned {len(outputs)} maps for {batch} images")
        maps = []
        for output in outputs:
            semseg = output["sem_seg"]
            if semseg.shape != (self.num_classes, height, width):
                raise RuntimeError(
                    f"FC-CLIP semantic map is {tuple(semseg.shape)}, expected {(self.num_classes, height, width)}"
                )
            maps.append(semseg)
        # Official semantic inference returns probabilities. log keeps argmax
        # and makes the attack cross-entropy a negative log-likelihood.
        return torch.log(torch.stack(maps, dim=0).clamp_min(1e-8))
