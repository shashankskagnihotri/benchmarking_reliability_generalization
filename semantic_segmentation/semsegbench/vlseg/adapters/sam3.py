"""SAM 3 text-prompted image model.

The official processor runs under ``torch.inference_mode`` and drops masks below a
confidence threshold. This adapter calls the same image forward without that
wrapper. For each dataset class the score is the sum over query masks of
``sigmoid(class logit) * sigmoid(presence) * sigmoid(upsampled mask)``. There is
no confidence threshold, so a low-confidence query still contributes a small
differentiable value. An empty query set contributes an all-zero map.

No points, boxes, exemplars, or ground-truth prompts are passed. The text is the
stripped dataset class name.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..prompts import prompt_nouns

REPO = Path(__file__).resolve().parents[4]
SAM3_ROOT = REPO / "semantic_segmentation" / "third_party" / "sam3"
CHECKPOINT = REPO / "semantic_segmentation" / "checkpoints" / "vlseg" / "sam3_hf" / "sam3.pt"
BPE = SAM3_ROOT / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
RESOLUTION = 1008
# One grounding pass covers this many class names. The vision features are
# computed once. A larger chunk is faster; 8 fits the 48 GB cards with the
# attack graph checkpointed one chunk at a time.
CHUNK = 8


def _install_differentiable_addmm() -> None:
    """Replace the fused GEMM before any SAM 3 forward.

    ``sam3.perflib.fused.addmm_act`` refuses autograd, detaches the weights, and
    returns bfloat16. ``sam3.model.vitdet`` holds its own binding of that
    function, and the ViT MLP calls that binding. Both names are pointed at one
    fp32 ``F.linear`` plus GELU or ReLU, with the result cast back to the
    activation dtype. Clean evaluation and attacks use this same function.
    Weights stay frozen; the image gradient flows through the input.
    """
    import sam3.model.vitdet as vitdet
    import sam3.perflib.fused as fused

    def addmm_act(activation, linear, mat1):
        dtype = mat1.dtype
        bias = linear.bias
        hidden = F.linear(
            mat1.float(),
            linear.weight.float(),
            None if bias is None else bias.float(),
        )
        if activation in (F.relu, torch.nn.ReLU):
            hidden = F.relu(hidden)
        elif activation in (F.gelu, torch.nn.GELU):
            hidden = F.gelu(hidden)
        else:
            raise ValueError(f"Unexpected activation {activation}")
        return hidden.to(dtype)

    vitdet.addmm_act = addmm_act
    fused.addmm_act = addmm_act


class SAM3Segmentor:
    def __init__(self, spec: dict, device: str):
        if str(SAM3_ROOT) not in sys.path:
            sys.path.insert(0, str(SAM3_ROOT))
        _install_differentiable_addmm()
        from sam3.model.data_misc import FindStage
        from sam3.model_builder import build_sam3_image_model

        if not CHECKPOINT.is_file():
            raise FileNotFoundError(CHECKPOINT)
        if not BPE.is_file():
            raise FileNotFoundError(BPE)
        self.device = device
        self.nouns = prompt_nouns(spec["dataset"])
        self.FindStage = FindStage
        model = build_sam3_image_model(
            bpe_path=str(BPE),
            device="cpu",
            eval_mode=True,
            checkpoint_path=None,
            load_from_HF=False,
            enable_segmentation=True,
            enable_inst_interactivity=False,
            compile=False,
        )
        self.checkpoint_status = _load_detector(model, CHECKPOINT)
        print(f"checkpoint_status {self.checkpoint_status}", flush=True)
        self.model = model.to(device)
        self._text_cache = None
        self._text_cache_device = None
        self.freeze()

    def freeze(self):
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def scores(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[0] != 1 or image.shape[1] != 3:
            raise RuntimeError(f"SAM 3 expected one RGB image, got {tuple(image.shape)}")
        height, width = image.shape[-2:]
        processed = _preprocess(image)
        backbone_out = self.model.backbone.forward_image(processed)
        packed = _pack_backbone(backbone_out)
        # Class text does not depend on the image. It is encoded once per
        # segmentor, detached, and cloned for this call so a grounding chunk
        # cannot edit the cache. The values match a fresh detached forward_text.
        # No points, boxes, or other geometric prompts are added.
        text = self._text_features(image.device)
        pieces = []
        for start in range(0, len(self.nouns), CHUNK):
            ids = tuple(range(start, min(start + CHUNK, len(self.nouns))))
            if torch.is_grad_enabled():
                def _run(*tensors, _ids=ids):
                    return _chunk_score(self.model, text, _ids, height, width, *tensors)

                piece = checkpoint(_run, *packed, use_reentrant=False)
            else:
                with torch.no_grad():
                    piece = _chunk_score(self.model, text, ids, height, width, *packed)
            pieces.append(piece)
        scores = torch.cat(pieces, dim=0).unsqueeze(0)
        if scores.shape != (1, len(self.nouns), height, width):
            raise RuntimeError(f"SAM 3 score shape {tuple(scores.shape)}")
        return scores

    def _text_features(self, device) -> dict:
        device = torch.device(device)
        if self._text_cache is None or self._text_cache_device != device:
            with torch.no_grad():
                text = self.model.backbone.forward_text(list(self.nouns), device=device)
            self._text_cache = {
                key: value.detach() if torch.is_tensor(value) else value for key, value in text.items()
            }
            self._text_cache_device = device
        return {
            key: value.detach().clone() if torch.is_tensor(value) else value
            for key, value in self._text_cache.items()
        }


def _preprocess(image: torch.Tensor) -> torch.Tensor:
    # Official PIL path quantizes to uint8 before the bilinear resize. The
    # benchmark attack needs a gradient, so this is the same 0.5/0.5
    # normalization on a differentiable bilinear resize of image/255.
    scaled = image.float() / 255.0
    scaled = F.interpolate(scaled, size=(RESOLUTION, RESOLUTION), mode="bilinear", align_corners=False)
    return (scaled - 0.5) / 0.5


def _pack_backbone(backbone_out: dict) -> tuple:
    fpn = list(backbone_out["backbone_fpn"])
    pos = list(backbone_out["vision_pos_enc"])
    if len(fpn) != len(pos):
        raise RuntimeError(f"SAM 3 feature levels {len(fpn)} and positions {len(pos)} differ")
    return (backbone_out["vision_features"], *fpn, *pos)


def _unpack_backbone(packed: tuple) -> dict:
    vision, *rest = packed
    if len(rest) % 2 != 0:
        raise RuntimeError(f"SAM 3 packed backbone has {len(rest)} level tensors")
    n_levels = len(rest) // 2
    return {
        "vision_features": vision,
        "backbone_fpn": list(rest[:n_levels]),
        "vision_pos_enc": list(rest[n_levels:]),
    }


def _chunk_score(model, text: dict, text_ids: tuple, height: int, width: int, *packed) -> torch.Tensor:
    from sam3.model.data_misc import FindStage

    device = packed[0].device
    count = len(text_ids)
    backbone_out = _unpack_backbone(packed)
    backbone_out.update(text)
    find_stage = FindStage(
        img_ids=torch.zeros(count, device=device, dtype=torch.long),
        text_ids=torch.tensor(text_ids, device=device, dtype=torch.long),
        input_boxes=None,
        input_boxes_mask=None,
        input_boxes_label=None,
        input_points=None,
        input_points_mask=None,
    )
    outputs = model.forward_grounding(
        backbone_out=backbone_out,
        find_input=find_stage,
        geometric_prompt=model._get_dummy_prompt(num_prompts=count),
        find_target=None,
    )
    return _semantic_chunk(outputs, count, height, width)


def _semantic_chunk(outputs: dict, count: int, height: int, width: int) -> torch.Tensor:
    logits = outputs["pred_logits"]
    presence = outputs["presence_logit_dec"]
    masks = outputs["pred_masks"]
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
    if logits.ndim == 3 and logits.shape[-1] == 1:
        logits = logits[..., 0]
    if masks.ndim == 3:
        masks = masks.unsqueeze(0)
    if logits.ndim != 2 or masks.ndim != 4 or logits.shape[0] != count or masks.shape[:2] != logits.shape:
        raise RuntimeError(
            f"SAM 3 chunk shapes logits {tuple(outputs['pred_logits'].shape)} "
            f"presence {tuple(outputs['presence_logit_dec'].shape)} "
            f"masks {tuple(outputs['pred_masks'].shape)} count {count}"
        )
    queries = logits.shape[1]
    presence = _presence_per_query(presence, count, queries)
    probabilities = logits.sigmoid() * presence.sigmoid()
    flat = masks.reshape(count * queries, 1, masks.shape[-2], masks.shape[-1])
    flat = F.interpolate(flat, size=(height, width), mode="bilinear", align_corners=False).sigmoid()
    soft = flat.reshape(count, queries, height, width)
    return (soft * probabilities[:, :, None, None]).sum(dim=1)


def _presence_per_query(presence: torch.Tensor, count: int, queries: int) -> torch.Tensor:
    if presence.ndim == 3 and presence.shape[-1] == 1:
        presence = presence[..., 0]
    if presence.ndim == 2 and presence.shape == (count, 1):
        return presence.expand(count, queries)
    if presence.ndim == 2 and presence.shape == (count, queries):
        return presence
    if presence.ndim == 1 and presence.numel() == 1:
        return presence.reshape(1, 1).expand(count, queries)
    if presence.ndim == 1 and presence.numel() == count:
        return presence.reshape(count, 1).expand(count, queries)
    if presence.ndim == 1 and presence.numel() == queries and count == 1:
        return presence.reshape(1, queries)
    raise RuntimeError(f"SAM 3 presence shape {tuple(presence.shape)} for {count} prompts and {queries} queries")


def _load_detector(model, path: Path) -> str:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("model"), dict):
        checkpoint = checkpoint["model"]
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"{path} is not a state dict")
    detector = {key.replace("detector.", ""): value for key, value in checkpoint.items() if "detector" in key}
    source = "detector"
    if not detector:
        detector = checkpoint
        source = "raw"
    incompatible = model.load_state_dict(detector, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    # The published image checkpoint also contains the SAM 2 interactive neck.
    # The text-only model does not build that neck, so those tensors are not
    # parameters of this forward. Every text-model parameter must still load.
    extra = [key for key in unexpected if not key.startswith("backbone.vision_backbone.sam2_")]
    if missing or extra:
        raise RuntimeError(
            f"SAM 3 load from {source} keys is not exact: "
            f"missing={missing[:20]} unexpected={extra[:20]}"
        )
    return f"loaded {source} keys={len(detector)} missing=0 unused_sam2_neck={len(unexpected)}"
