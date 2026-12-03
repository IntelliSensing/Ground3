"""
Dataset for GRPO training on the reference-guided detection task.

Matches the input construction of `ReferenceGuidedDataset` in `dataset.py`
(task token `<REFERENCE_GUIDED_TO_OD>`, mode_weights for visual/text/both),
but returns *raw* items so the GRPO trainer can build encoder inputs at
sampling time and keep GT boxes around for the reward.
"""

from __future__ import annotations

import json
import math
import random
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as maskUtils

from torch.utils.data import Dataset

from .models import Florence2Processor


_TASK_TOKEN = "<REFERENCE_GUIDED_TO_OD>"


def _join_categories(cats: List[str]) -> str:
    if not cats:
        return "unknown object"
    if len(cats) == 1:
        return cats[0]
    if len(cats) == 2:
        return f"{cats[0]} and {cats[1]}"
    return ", ".join(cats[:-1]) + f", and {cats[-1]}"


def _dataset_root(path: str) -> str:
    parts = str(path).split("/")
    if "datasets" in parts:
        i = parts.index("datasets")
        if i + 1 < len(parts):
            return parts[i + 1]
    return parts[0] if parts else ""


def _modality_from_path(path: str) -> str:
    # Ground3-160K lacks modal_type; infer it from the dataset root.
    # SARDet_100K is the SAR source, while the other roots are optical data.
    root = _dataset_root(path).upper()
    return "SAR" if "SARDET" in root else "OPT"


def _modal_type_from_item(data: Dict[str, Any]) -> str:
    existing = data.get("modal_type")
    if existing:
        return str(existing)
    ref_path = data.get("visual_prompt", {}).get("image_path", "")
    tgt_path = data.get("file_name", "")
    return f"{_modality_from_path(ref_path)}-{_modality_from_path(tgt_path)}"


def _pair_type_from_item(data: Dict[str, Any]) -> str:
    existing = data.get("pair_type")
    if existing:
        return str(existing)
    ref_path = data.get("visual_prompt", {}).get("image_path", "")
    tgt_path = data.get("file_name", "")
    return f"{_dataset_root(ref_path)}-{_dataset_root(tgt_path)}"


def _build_reference_str(mode: str, category_str: str) -> str:
    if mode == "visual":
        return "The target category is highlighted by a red visual prompt in the second image."
    if mode == "text":
        return f"The prompted category is {category_str}."
    return (
        "The target category is highlighted by a red visual prompt in the second image, "
        f"and the prompted category is {category_str}."
    )


def _render_visual_prompt(visual_prompt_dict: Dict[str, Any], visual_prompt_type: str) -> Image.Image:
    """Render the reference image with the requested visual prompt overlay.

    Kept compatible with `VisPromptSFTDataset.render_visual_prompt` so that
    SFT and GRPO see exactly the same reference image.
    """
    if visual_prompt_type == "random":
        available = []
        if visual_prompt_dict.get("bbox_prompt") is not None:
            available.append("bbox")
        if visual_prompt_dict.get("point_prompt") is not None:
            available.append("point")
        if visual_prompt_dict.get("mask_prompt") is not None:
            available.append("mask")
        visual_prompt_type = random.choice(available) if available else "bbox"

    ref_path = visual_prompt_dict.get("image_path")
    if ref_path is None:
        raise ValueError("visual_prompt dict missing 'image_path'")

    img = Image.open(ref_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    if visual_prompt_type == "mask" and visual_prompt_dict.get("mask_prompt"):
        for mk in visual_prompt_dict["mask_prompt"]:
            if mk is None:
                continue
            if isinstance(mk.get("counts"), list):
                mk["counts"] = mk["counts"][0]
            m = maskUtils.decode(mk).astype(bool)
            mask_rgba = np.zeros((m.shape[0], m.shape[1], 4), dtype=np.uint8)
            mask_rgba[..., 0] = 255
            mask_rgba[..., 3] = (m * 128).astype(np.uint8)
            overlay = Image.alpha_composite(overlay, Image.fromarray(mask_rgba, mode="RGBA"))

    if visual_prompt_type == "bbox" and visual_prompt_dict.get("bbox_prompt"):
        for bbox in visual_prompt_dict["bbox_prompt"]:
            if bbox is not None and len(bbox) == 4:
                x1, y1, x2, y2 = bbox
                draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0, 255), width=3)

    if visual_prompt_type == "point" and visual_prompt_dict.get("point_prompt"):
        for pt in visual_prompt_dict["point_prompt"]:
            if pt is not None and len(pt) >= 2:
                cx, cy = pt[0], pt[1]
                draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(255, 0, 0, 204))

    return Image.alpha_composite(img, overlay).convert("RGB")


class ReferenceGuidedGRPODataset(Dataset):
    """GRPO dataset producing raw samples for the reference-guided task.

    Each `__getitem__` returns a dict that the trainer's `compute_loss` uses
    to build encoder inputs and reward signals. `collate_fn` only batches
    the dicts into a list; the trainer does the heavy lifting at sampling
    time so we can keep the GT boxes around per sample.
    """

    MODES = ("visual", "text", "both")
    TASK_TOKEN = _TASK_TOKEN

    def __init__(
        self,
        processor: Florence2Processor,
        data_args,
        visual_prompt_type: str = "random",
    ):
        super().__init__()
        self.processor = processor
        self.data_args = data_args
        if visual_prompt_type not in ("bbox", "point", "mask", "random"):
            raise ValueError(
                "visual_prompt_type must be one of bbox / point / mask / random"
            )
        self.visual_prompt_type = visual_prompt_type

        # parse mode weights: "visual,text,both"
        raw = getattr(data_args, "mode_weights", "2,2,1") or "2,2,1"
        weights = [float(w) for w in raw.split(",")]
        if len(weights) != 3 or sum(weights) <= 0:
            raise ValueError(f"mode_weights must have 3 positive entries, got {raw!r}")
        self.mode_weights = weights

        # Reference-guided uses the templated task-prompt-with-input
        self.prompt_template = (
            Florence2Processor.task_prompts_with_input[_TASK_TOKEN]
        )

        # load data (single mode only; reference-guided ground3-160k is single file)
        assert data_args.dataset_mode == "single", (
            "GRPO reference-guided dataset only supports dataset_mode=='single'."
        )
        assert len(data_args.data_path) == 1, "data_path must have exactly one entry."
        with open(data_args.data_path[0], "r") as f:
            self.list_data_dict: List[Dict[str, Any]] = json.load(f)

        # optional exclude_classes (mirrors SFT zero-shot setup)
        raw_exclude = getattr(data_args, "exclude_classes", None)
        if raw_exclude:
            excluded = set(c.strip().lower() for c in raw_exclude.split(","))
            before = len(self.list_data_dict)
            self.list_data_dict = [
                d for d in self.list_data_dict
                if not any(
                    c.lower() in excluded
                    for c in d.get("visual_prompt", {}).get("prompt_class", [])
                )
            ]
            print(
                f"[GRPO] exclude_classes={sorted(excluded)} filtered "
                f"{before - len(self.list_data_dict)} samples; "
                f"{len(self.list_data_dict)} remain."
            )

        # Drop samples whose target `response` can't fit in the rollout budget.
        # Their generations would be truncated -> incomplete boxes -> noisy IoU
        # reward that pollutes RL. Tokenized once here (batched, ~seconds).
        max_resp = getattr(data_args, "max_response_tokens", None)
        if max_resp:
            before = len(self.list_data_dict)
            responses = [d.get("response", "") for d in self.list_data_dict]
            keep_mask: List[bool] = []
            B = 2000
            for i in range(0, len(responses), B):
                enc = self.processor.tokenizer(
                    responses[i:i + B], add_special_tokens=True
                )["input_ids"]
                keep_mask.extend(len(e) <= max_resp for e in enc)
            self.list_data_dict = [
                d for d, keep in zip(self.list_data_dict, keep_mask) if keep
            ]
            print(
                f"[GRPO] max_response_tokens={max_resp} filtered "
                f"{before - len(self.list_data_dict)} over-long samples; "
                f"{len(self.list_data_dict)} remain."
            )

        # Optional subsample of the post-filter set for fast iteration.
        frac = getattr(data_args, "data_fraction", 1.0)
        if frac is not None and 0.0 < frac < 1.0:
            before = len(self.list_data_dict)
            n_keep = max(1, int(before * frac))
            seed = getattr(data_args, "data_fraction_seed", 42)
            idx = list(range(before))
            random.Random(seed).shuffle(idx)
            keep = set(idx[:n_keep])
            self.list_data_dict = [
                d for i, d in enumerate(self.list_data_dict) if i in keep
            ]
            print(
                f"[GRPO] data_fraction={frac} (seed={seed}) subsampled "
                f"{before} -> {len(self.list_data_dict)} samples."
            )

    def __len__(self) -> int:
        return len(self.list_data_dict)

    def _pick_mode(self) -> str:
        return random.choices(self.MODES, weights=self.mode_weights, k=1)[0]

    def __getitem__(self, i: int) -> Dict[str, Any]:
        data = self.list_data_dict[i]
        prompt_class: List[str] = data["visual_prompt"]["prompt_class"]
        category_str = _join_categories(prompt_class)

        mode = self._pick_mode()
        reference_str = _build_reference_str(mode, category_str)
        text_input = self.prompt_template.format(input=reference_str)

        # GT boxes grouped by class: list-of-list per category in `data["label"]`
        gt_by_class: Dict[str, List[List[float]]] = {}
        for cls, boxes in zip(prompt_class, data.get("label", [])):
            if not boxes:
                continue
            gt_by_class.setdefault(cls, []).extend(boxes)

        return {
            "target_image_path": data["file_name"],
            "ref_image_path": data["visual_prompt"]["image_path"],
            "visual_prompt": data["visual_prompt"],
            "mode": mode,
            "text_input": text_input,
            "prompt_class": prompt_class,
            "gt_by_class": gt_by_class,
            "category_str": category_str,
            "modal_type": _modal_type_from_item(data),
            "pair_type": _pair_type_from_item(data),
        }

    def deal_with_multidataset_mode(self, epoch: int = 0):
        # Kept for compatibility with DatasetResetCallback; no-op in single mode.
        return

    def collate_fn(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {"batch_data": batch}

    # Convenience for the trainer to materialize PIL images right before sampling.
    def build_images(self, item: Dict[str, Any]) -> List[Image.Image]:
        target_img = Image.open(item["target_image_path"]).convert("RGB")
        images = [target_img]
        if item["mode"] in ("visual", "both"):
            ref_img = _render_visual_prompt(item["visual_prompt"], self.visual_prompt_type)
            images.append(ref_img)
        return images
