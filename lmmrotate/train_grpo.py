"""
GRPO training for the reference-guided detection task with Florence-2.

Design notes
------------
* Task: <REFERENCE_GUIDED_TO_OD>, same encoder inputs as the SFT
  `ReferenceGuidedDataset` (visual / text / both modes).
* Policy: a Florence-2 checkpoint (typically the SFT model).
* Reference: a frozen deep-copy of the policy at start-of-training; used
  only for the KL term.
* Reward: parse the generated text into bboxes via the processor, then
  compute a soft per-class IoU-weighted F1 against the GT boxes. The
  reward function is intentionally close to the inference-time metric so
  that improving the reward improves the eval F1 directly.

Loss (per item, per token):

    advantage_i  = (R_i - mean_g R) / (std_g R + eps)        # group-norm
    logp_t       = log policy(target_t | x, target_<t)       # grad
    old_logp_t   = logp_t.detach()
    ratio_t      = exp(logp_t - old_logp_t)                  # == 1 numerically
    surr1_t      = ratio_t * advantage_i
    surr2_t      = clip(ratio_t, 1-eps, 1+eps) * advantage_i
    kl_t         = exp(ref_logp_t - logp_t) - (ref_logp_t - logp_t) - 1  # k3, >=0
    loss_t       = -min(surr1_t, surr2_t) + beta * kl_t
    loss         = masked_mean over (B, G, T)

Bugs fixed vs. the previous implementation
------------------------------------------
* k3 KL (always >=0) instead of plain (logp - ref_logp).
* Generation and log-prob scoring run with dropout disabled (eval mode)
  while still keeping gradients for the policy log-probs. This avoids a
  policy/reference KL explosion caused purely by train/eval stochasticity.
* No std-clamp / no logprob-clamp.
* PPO-clip surrogate kept around (with old_logp = logp.detach() it is a
  no-op numerically but gives the right gradient form and is ready for
  multi-epoch use later).
* When a group has zero variance we simply zero-out its advantages; we
  never resample at a different temperature.
"""

from __future__ import annotations

import copy
import os
import pathlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import torch.distributed as dist
import transformers

from lmmrotate.dataset_grpo import ReferenceGuidedGRPODataset
from lmmrotate.trainer import (
    CustomTrainer,
    DatasetResetCallback,
    initialize_model_and_processor,
)


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


@dataclass
class ModelArguments:
    model_type: Optional[str] = field(default="florence2")
    model_name_or_path: Optional[str] = field(default="microsoft/florence-2-large")
    image_square_length: Optional[int] = field(default=None)
    language_model_max_length: Optional[int] = field(default=None)
    model_revision: Optional[str] = field(default=None)
    language_model_lora: Optional[int] = field(default=None)
    MoE_Block_inds: Optional[str] = field(default="[[], [], [], []]")
    num_experts: Optional[int] = field(default=2)
    modality_ffn: Optional[bool] = field(default=False)
    moe_subblock: Optional[str] = field(default="spatial")
    ref_compress_mode: Optional[str] = field(default="none")
    # --- dual-teacher GRPO (train_grpo_dual_teacher.py) ---
    # When set, the per-sample KL anchor is routed by reference mode instead of
    # the single frozen-policy ref: text-mode -> text_teacher, visual/both -> visual_teacher.
    text_teacher_ckpt: Optional[str] = field(default=None)
    visual_teacher_ckpt: Optional[str] = field(default=None)
    # the visual teacher is a ModalityFFN model -> needs its MoE placement to be rebuilt.
    visual_teacher_modality_ffn: Optional[bool] = field(default=True)
    visual_teacher_moe_block_inds: Optional[str] = field(default="[[0],[0],[0,2,4,6,8],[0]]")
    visual_teacher_num_experts: Optional[int] = field(default=2)
    # on-policy 蒸馏温度（lmmrotate.train_opd / train_opd_dualteacher 用,与 GRPO 共用 ModelArguments/parse_args）。
    distill_temperature: Optional[float] = field(default=1.0)
    # train_opd.py 专用：教师打分时是否无视学生当前样本的采样 mode，强制用 visual+text(both)
    # 构造教师自己的 encoder 输入（学生 rollout 仍按原 mode 采样，不受影响）。默认 False = 教师
    # 和学生看一样的 mode（现有行为不变）。开启后 text-only 样本的教师会额外看到视觉参考图，
    # 这是刻意做的 privileged-information 消融，不是默认行为，谨慎对着 text overall F1 看有没有掉。
    teacher_always_both: Optional[bool] = field(default=False)


@dataclass
class DataArguments:
    data_type: str = field(default="REFERENCE_GUIDED")
    data_path: str = field(default=None, metadata={"nargs": "+"})
    image_folder: Optional[str] = field(default=None, metadata={"nargs": "+"})
    dataset_mode: str = field(default="single")
    visual_prompt_type: str = field(default="random")
    response_format: Optional[str] = field(default="florence2")
    mode_weights: Optional[str] = field(default="2,2,1")
    exclude_classes: Optional[str] = field(default=None)
    # Drop training samples whose tokenized `response` exceeds this many tokens
    # (they can't be represented within the rollout budget, so their truncated
    # generations would yield noisy IoU rewards). Defaults to max_new_tokens.
    max_response_tokens: Optional[int] = field(default=None)
    # Use only this fraction of the post-filter samples (random, fixed seed) for
    # fast iteration. 1.0 = full dataset. Default 0.1.
    data_fraction: float = field(default=0.1)
    data_fraction_seed: int = field(default=42)


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    full_determinism: bool = field(default=False)
    freeze_language: bool = field(default=False)
    freeze_vision: bool = field(default=True)
    freeze_multimodal_projection: bool = field(default=False)
    freeze_vision_except_moe: bool = field(default=False)
    attn_implementation: str = field(default="flash_attention_2")
    remove_unused_columns: bool = field(default=False)

    # GRPO-specific
    num_samples: int = field(default=4, metadata={"help": "Group size G."})
    temperature: float = field(default=1.0)
    top_p: float = field(default=0.95)
    max_new_tokens: int = field(default=1024)
    beta: float = field(default=0.04, metadata={"help": "KL coefficient."})
    epsilon: float = field(default=0.2, metadata={"help": "PPO clip range."})
    advantage_std_eps: float = field(default=1e-4)
    advantage_std_floor: float = field(default=0.0, metadata={
        "help": "Groups whose in-group reward std is <= this floor get zero "
                "advantage (masked out, DAPO-style). 0.0 keeps the old "
                "behavior (only exact-tie groups masked via advantage_std_eps). "
                "Raising it (e.g. 0.05) drops near-saturated groups whose tiny "
                "reward differences would otherwise be amplified to full-scale "
                "advantages by the std normalization.",
    })
    iou_power: float = field(default=1.0, metadata={
        "help": "Power applied to IoUs in soft-TP. 1.0 = raw IoU, >1 penalizes low IoU.",
    })
    reward_no_pred_no_gt: float = field(default=1.0)
    reward_geom: str = field(default="iou", metadata={
        "help": "Per-pair TP geometry for the soft-F1 reward: 'iou' (default, "
                "unchanged), 'diou' (graded credit for non-overlapping misses), "
                "or 'sar_diou' (use DIoU only for SAR-related samples).",
    })
    log_reward_samples: bool = field(default=True)


def parse_args() -> Tuple[ModelArguments, DataArguments, TrainingArguments]:
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    data_args.language_model_max_length = model_args.language_model_max_length
    if data_args.max_response_tokens is None:
        data_args.max_response_tokens = training_args.max_new_tokens
    data_args.model_type = model_args.model_type
    model_args.response_format = data_args.response_format
    return model_args, data_args, training_args


# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------


def _iou_xyxy(box_a: List[float], box_b: List[float]) -> float:
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _diou_xyxy(box_a: List[float], box_b: List[float]) -> float:
    """Distance-IoU in (-1, 1]: IoU - center_dist^2 / enclosing_diag^2.

    Unlike plain IoU it stays informative when the boxes do NOT overlap
    (decays smoothly toward -1 as they move infinitely far apart, = 1 on a
    perfect match). Used only by the 'diou' reward variant; rescaled to
    [0, 1] there so the F1 math stays valid.
    """
    iou = _iou_xyxy(box_a, box_b)
    cx_a, cy_a = (box_a[0] + box_a[2]) / 2.0, (box_a[1] + box_a[3]) / 2.0
    cx_b, cy_b = (box_b[0] + box_b[2]) / 2.0, (box_b[1] + box_b[3]) / 2.0
    center_d2 = (cx_a - cx_b) ** 2 + (cy_a - cy_b) ** 2
    ex1, ey1 = min(box_a[0], box_b[0]), min(box_a[1], box_b[1])
    ex2, ey2 = max(box_a[2], box_b[2]), max(box_a[3], box_b[3])
    enclose_d2 = (ex2 - ex1) ** 2 + (ey2 - ey1) ** 2
    if enclose_d2 <= 0.0:
        return iou  # degenerate (identical point boxes)
    return iou - center_d2 / enclose_d2


def _clip_box(box: List[float], w: int, h: int) -> List[float]:
    x1 = float(max(0, min(box[0], w)))
    y1 = float(max(0, min(box[1], h)))
    x2 = float(max(0, min(box[2], w)))
    y2 = float(max(0, min(box[3], h)))
    return [x1, y1, x2, y2]


def soft_f1_reward(
    pred_by_class: Dict[str, List[List[float]]],
    gt_by_class: Dict[str, List[List[float]]],
    iou_power: float = 1.0,
    eps: float = 1e-8,
    no_pred_no_gt: float = 1.0,
) -> float:
    """Soft IoU-weighted F1 across all (cls, box) pairs.

    * Predictions of a class missing from GT contribute as FP.
    * Same-class matches are greedy by IoU (highest first), no threshold,
      and the "soft" TP credit is `sum(IoU^iou_power)`.
    * Reward is `2*P*R / (P+R)` with soft-TP, clipped to [0, 1].
    * When there are no predictions and no GT, returns `no_pred_no_gt`
      (default 1.0 = "perfect, nothing to find").
    """
    flat_preds: List[Tuple[str, List[float]]] = [
        (cls, box) for cls, boxes in pred_by_class.items() for box in boxes
    ]
    flat_gts: List[Tuple[str, List[float]]] = [
        (cls, box) for cls, boxes in gt_by_class.items() for box in boxes
    ]

    n_pred, n_gt = len(flat_preds), len(flat_gts)
    if n_pred == 0 and n_gt == 0:
        return float(no_pred_no_gt)
    if n_pred == 0 or n_gt == 0:
        return 0.0

    candidates: List[Tuple[float, int, int]] = []
    for pi, (pc, pb) in enumerate(flat_preds):
        for gi, (gc, gb) in enumerate(flat_gts):
            if pc != gc:
                continue
            iou = _iou_xyxy(pb, gb)
            if iou > 0:
                candidates.append((iou, pi, gi))

    candidates.sort(reverse=True, key=lambda x: x[0])
    used_p, used_g = set(), set()
    matched_ious: List[float] = []
    for iou, pi, gi in candidates:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        matched_ious.append(iou)

    soft_tp = sum(iou ** iou_power for iou in matched_ious)
    precision = soft_tp / (n_pred + eps)
    recall = soft_tp / (n_gt + eps)
    if precision + recall <= 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall + eps))


def soft_f1_reward_diou(
    pred_by_class: Dict[str, List[List[float]]],
    gt_by_class: Dict[str, List[List[float]]],
    iou_power: float = 1.0,
    eps: float = 1e-8,
    no_pred_no_gt: float = 1.0,
) -> float:
    """Same soft-F1 as `soft_f1_reward`, but the per-pair TP credit is a
    DIoU score rescaled to [0, 1]:  score = (DIoU + 1) / 2.

    Key differences vs the IoU variant:
    * Same-class pairs are candidates EVEN WITH NO OVERLAP (the whole point
      of DIoU is to keep a graded signal for near/far misses), ranked by the
      DIoU score instead of IoU.
    * score in [0, 1]: a perfect box -> 1; a box drifting infinitely far -> 0,
      so the precision/recall/F1 math is unaffected (no negative blow-up).
    Edge cases (no-pred/no-gt) are identical to the IoU variant.
    """
    flat_preds: List[Tuple[str, List[float]]] = [
        (cls, box) for cls, boxes in pred_by_class.items() for box in boxes
    ]
    flat_gts: List[Tuple[str, List[float]]] = [
        (cls, box) for cls, boxes in gt_by_class.items() for box in boxes
    ]

    n_pred, n_gt = len(flat_preds), len(flat_gts)
    if n_pred == 0 and n_gt == 0:
        return float(no_pred_no_gt)
    if n_pred == 0 or n_gt == 0:
        return 0.0

    candidates: List[Tuple[float, int, int]] = []
    for pi, (pc, pb) in enumerate(flat_preds):
        for gi, (gc, gb) in enumerate(flat_gts):
            if pc != gc:
                continue
            # rescale DIoU (-1, 1] -> (0, 1]; keep ALL same-class pairs so
            # non-overlapping near-misses still get a (small) graded credit.
            score = (_diou_xyxy(pb, gb) + 1.0) / 2.0
            score = min(1.0, max(0.0, score))
            candidates.append((score, pi, gi))

    candidates.sort(reverse=True, key=lambda x: x[0])
    used_p, used_g = set(), set()
    matched_scores: List[float] = []
    for score, pi, gi in candidates:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        matched_scores.append(score)

    soft_tp = sum(s ** iou_power for s in matched_scores)
    precision = soft_tp / (n_pred + eps)
    recall = soft_tp / (n_gt + eps)
    if precision + recall <= 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall + eps))


# Reward-geometry registry: select with --reward_geom {iou,diou,sar_diou}.
REWARD_FNS = {"iou": soft_f1_reward, "diou": soft_f1_reward_diou}
REWARD_GEOMS = ("iou", "diou", "sar_diou")


def _modality_from_path(path: str) -> str:
    root = ""
    parts = str(path).split("/")
    if "datasets" in parts:
        i = parts.index("datasets")
        if i + 1 < len(parts):
            root = parts[i + 1]
    root = (root or str(path)).upper()
    return "SAR" if "SARDET" in root else "OPT"


def _modality_id_from_path(path: str) -> int:
    """ModalityFFN route id: 1 = SAR (path under a SARDet* dataset), 0 = OPT."""
    return 1 if _modality_from_path(path) == "SAR" else 0


def _modal_type_from_item(item: Dict[str, Any]) -> str:
    modal_type = item.get("modal_type")
    if modal_type:
        return str(modal_type).upper()
    ref_mod = _modality_from_path(item.get("ref_image_path", ""))
    tgt_mod = _modality_from_path(item.get("target_image_path", ""))
    return f"{ref_mod}-{tgt_mod}"


def _split_modal_type(modal_type: str) -> Tuple[str, str]:
    parts = str(modal_type).upper().split("-")
    ref_mod = parts[0] if len(parts) > 0 else ""
    tgt_mod = parts[1] if len(parts) > 1 else ""
    return ref_mod, tgt_mod


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class GRPOTrainer(CustomTrainer):
    def __init__(
        self,
        *args,
        ref_model=None,
        model_args=None,
        data_args=None,
        training_args=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if ref_model is None:
            raise ValueError("GRPOTrainer requires a reference model for the KL term.")
        self.ref_model = ref_model
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)

        self.model_args = model_args
        self.data_args = data_args
        self.training_args = training_args

        self.num_samples = int(training_args.num_samples)
        self.temperature = float(training_args.temperature)
        self.top_p = float(training_args.top_p)
        self.max_new_tokens = int(training_args.max_new_tokens)
        self.beta = float(training_args.beta)
        self.eps_clip = float(training_args.epsilon)
        self.adv_std_eps = float(training_args.advantage_std_eps)
        self.adv_std_floor = float(getattr(training_args, "advantage_std_floor", 0.0))
        # KL 稳定化夹值：参考模型与策略不同（双教师的 visual teacher）时，k3 KL 估计量
        # 及其梯度会在个别 token 上爆炸（教师比策略自信得多 → log-ratio 大正数 → exp 爆）。
        # 夹住 log-ratio（防 exp 溢出）+ 单 token KL 上限（防一个离群 token 主导 loss/梯度）。
        # 单教师 ref==策略初值、KL 全程 <0.3，这两个夹值对它是 no-op。
        self.kl_logratio_clip = 20.0
        self.kl_token_clip = 10.0
        self.iou_power = float(training_args.iou_power)
        self.reward_no_pred_no_gt = float(training_args.reward_no_pred_no_gt)
        self.reward_geom = str(training_args.reward_geom).lower()
        if self.reward_geom not in REWARD_GEOMS:
            raise ValueError(
                f"reward_geom must be one of {list(REWARD_GEOMS)}, got {self.reward_geom!r}")
        self.reward_fn = REWARD_FNS.get(self.reward_geom)
        self.log_reward_samples = bool(training_args.log_reward_samples)

        self.task_token = ReferenceGuidedGRPODataset.TASK_TOKEN
        self.pad_token_id = (
            self.processor.tokenizer.pad_token_id
            if self.processor.tokenizer.pad_token_id is not None
            else self.processor.tokenizer.eos_token_id
        )
        self.decoder_start_token_id = self.model.config.text_config.decoder_start_token_id

        # Hard-route ModalityFFN policy: if the loaded vision tower uses ModalityFFN,
        # feed per-image OPT/SAR labels (path-derived) to the policy AND the ref during
        # BOTH generation and scoring, so experts route exactly as in SFT/eval. Without
        # this every image defaults to expert 0 (OPT) -> SAR images use the wrong expert
        # and the run isn't really hard-routed.
        vision_cfg = getattr(getattr(self.model, "config", None), "vision_config", None)
        self.policy_modality_ffn = bool(getattr(vision_cfg, "modality_ffn", False))
        if self.policy_modality_ffn and self._is_rank0():
            print("[GRPO] policy ModalityFFN hard routing enabled (path-derived OPT/SAR labels).")

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _is_rank0(self) -> bool:
        return (not dist.is_initialized()) or dist.get_rank() == 0

    def _compute_dtype(self) -> torch.dtype:
        if self.args.bf16:
            return torch.bfloat16
        if self.args.fp16:
            return torch.float16
        return next(self.model.parameters()).dtype

    def _build_encoder_inputs(self, batch_data: List[Dict[str, Any]], device, dtype):
        train_ds: ReferenceGuidedGRPODataset = self.train_dataset  # type: ignore[assignment]
        images, texts, image_sizes = [], [], []
        for item in batch_data:
            pil_imgs = train_ds.build_images(item)
            images.append(pil_imgs)
            texts.append(item["text_input"])
            # image_size as (w, h) for post_process_generation; target image is index 0.
            image_sizes.append(pil_imgs[0].size)

        processor_inputs = self.processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
        ).to(device)
        processor_inputs["pixel_values"] = processor_inputs["pixel_values"].to(dtype)
        return processor_inputs, image_sizes

    def _expand_encoder_inputs(self, processor_inputs, G: int):
        """Repeat each batch item G times along the batch dim, handling
        variable per-item image counts.
        """
        image_counts = processor_inputs.get("image_counts")
        out = {
            "input_ids": processor_inputs["input_ids"].repeat_interleave(G, dim=0),
            "attention_mask": processor_inputs["attention_mask"].repeat_interleave(G, dim=0),
        }
        if image_counts is None:
            out["pixel_values"] = processor_inputs["pixel_values"].repeat_interleave(G, dim=0)
            return out

        out["image_counts"] = image_counts.repeat_interleave(G, dim=0)
        pixel_values = processor_inputs["pixel_values"]
        expanded = []
        cursor = 0
        for cnt in image_counts.tolist():
            chunk = pixel_values[cursor:cursor + cnt]
            expanded.append(chunk.repeat(G, 1, 1, 1))
            cursor += cnt
        out["pixel_values"] = torch.cat(expanded, dim=0)
        return out

    def _build_modality(self, batch_data, G, device):
        """Per-image OPT/SAR labels (1=SAR, 0=OPT) matching the (expanded) image order.
        build_images yields [target] (+ [ref] for visual/both); _expand_encoder_inputs
        tiles each item's image chunk G times contiguously, so mirror that with *G."""
        mods = []
        for item in batch_data:
            item_mods = [_modality_id_from_path(item.get("target_image_path", ""))]
            if item.get("mode") in ("visual", "both"):
                item_mods.append(_modality_id_from_path(item.get("ref_image_path", "")))
            mods.extend(item_mods * G)
        return torch.tensor(mods, dtype=torch.long, device=device)

    def _policy_modality(self, batch_data, G, device):
        """Modality labels for the policy/ref ModalityFFN, or None for plain models."""
        if not self.policy_modality_ffn:
            return None
        return self._build_modality(batch_data, G, device)

    def _parse_prediction(self, text: str, image_size: Tuple[int, int]) -> Dict[str, List[List[float]]]:
        try:
            parsed = self.processor.post_process_generation(
                text, task=self.task_token, image_size=image_size
            )
        except Exception:
            return {}
        result: Dict[str, List[List[float]]] = defaultdict(list)
        inner = parsed.get(self.task_token, parsed)
        bboxes = inner.get("bboxes", []) if isinstance(inner, dict) else []
        labels = inner.get("labels", []) if isinstance(inner, dict) else []
        w, h = image_size
        for box, lbl in zip(bboxes, labels):
            if len(box) != 4:
                continue
            result[str(lbl)].append(_clip_box(list(box), w, h))
        return result

    def _reward_geom_for_item(self, item: Dict[str, Any]) -> str:
        if self.reward_geom in REWARD_FNS:
            return self.reward_geom

        # sar_diou: use DIoU only when the localization target is SAR.
        # DIoU's center-distance term provides gradient direction for non-overlapping
        # boxes, which matters when detecting on SAR imagery. For OPT targets the
        # standard IoU signal is sufficient regardless of the reference modality.
        modal_type = _modal_type_from_item(item)
        _, tgt_mod = _split_modal_type(modal_type)
        return "diou" if tgt_mod == "SAR" else "iou"

    def _compute_rewards(
        self,
        generated_texts: List[str],
        batch_data: List[Dict[str, Any]],
        image_sizes: List[Tuple[int, int]],
        G: int,
    ) -> Tuple[torch.Tensor, List[List[float]], List[str]]:
        B = len(batch_data)
        rewards = torch.zeros(B, G, dtype=torch.float32)
        flat_rewards: List[List[float]] = []
        reward_geoms: List[str] = []
        for i, item in enumerate(batch_data):
            geom = self._reward_geom_for_item(item)
            reward_fn = REWARD_FNS[geom]
            reward_geoms.append(geom)
            gt_clipped: Dict[str, List[List[float]]] = {}
            w, h = image_sizes[i]
            for cls, boxes in item["gt_by_class"].items():
                gt_clipped[cls] = [_clip_box(list(b), w, h) for b in boxes]
            per_sample = []
            for g in range(G):
                text = generated_texts[i * G + g]
                pred = self._parse_prediction(text, (w, h))
                r = reward_fn(
                    pred, gt_clipped,
                    iou_power=self.iou_power,
                    no_pred_no_gt=self.reward_no_pred_no_gt,
                )
                rewards[i, g] = r
                per_sample.append(r)
            flat_rewards.append(per_sample)
        return rewards, flat_rewards, reward_geoms

    def _gather_logprobs(self, model_to_run, expanded_inputs, generated_ids, modality=None) -> torch.Tensor:
        """Run a forward on `model_to_run` and return per-token logprobs of
        the generated sequence. Output shape: (B*G, T-1).

        `modality` (optional, (total_images,) long) is only passed when scoring
        with a ModalityFFN model (the visual teacher) so its experts route by
        per-image SAR/OPT label; plain models are called exactly as before.
        """
        fwd_kwargs = dict(
            input_ids=expanded_inputs["input_ids"],
            pixel_values=expanded_inputs["pixel_values"],
            attention_mask=expanded_inputs["attention_mask"],
            image_counts=expanded_inputs.get("image_counts"),
            decoder_input_ids=generated_ids,
            use_cache=False,
        )
        if modality is not None:
            fwd_kwargs["modality"] = modality
        outputs = model_to_run(**fwd_kwargs)
        logits = outputs.logits  # (B*G, T, V), already cast to float in model
        # logits[:, t, :] predicts generated_ids[:, t+1]
        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
        targets = generated_ids[:, 1:].unsqueeze(-1)  # (B*G, T-1, 1)
        token_logp = log_probs.gather(-1, targets).squeeze(-1)
        return token_logp

    def _module_for_mode_switch(self, model):
        return model.module if hasattr(model, "module") else model

    def _policy_logprobs_no_dropout(self, model, expanded_inputs, generated_ids, modality=None) -> torch.Tensor:
        """Score sampled tokens with policy dropout disabled.

        The policy forward still tracks gradients; eval mode only disables
        stochastic layers so the initial policy/ref KL is near zero.
        """
        module = self._module_for_mode_switch(model)
        was_training = module.training
        module.eval()
        try:
            return self._gather_logprobs(model, expanded_inputs, generated_ids, modality=modality)
        finally:
            if was_training:
                module.train()

    def _compute_ref_logp(self, expanded_inputs, generated_ids, batch_data, G, device, dtype):
        """KL-anchor reference logprobs over the B*G generated sequences.

        Base behaviour: a single frozen-policy ref_model (standard GRPO). The ref is a
        copy of the policy, so it routes by the same per-image modality labels (built
        internally to keep this signature stable for the dual-teacher override).
        """
        with torch.no_grad():
            if next(self.ref_model.parameters()).device != device:
                self.ref_model.to(device=device, dtype=dtype)
            modality = self._policy_modality(batch_data, G, device)
            return self._gather_logprobs(self.ref_model, expanded_inputs, generated_ids, modality=modality)

    # ------------------------------------------------------------------
    # main GRPO step
    # ------------------------------------------------------------------

    def compute_loss(self, model, inputs, return_outputs=False):
        batch_data: List[Dict[str, Any]] = inputs["batch_data"]
        B = len(batch_data)
        G = self.num_samples
        device = next(model.parameters()).device
        dtype = self._compute_dtype()

        # 1. encoder inputs (one copy per batch item; we'll expand to G later)
        processor_inputs, image_sizes = self._build_encoder_inputs(batch_data, device, dtype)

        # 2. sample G outputs per item (no grad, on the *training* model)
        gen_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            temperature=self.temperature,
            top_p=self.top_p,
            num_return_sequences=G,
            num_beams=1,
            use_cache=True,
            early_stopping=False,
            pad_token_id=self.pad_token_id,
            # !!! 千万不要改成 0 !!!  保持 =3（generation_config 的默认值）。
            # no_repeat_ngram_size=0 时，采样会把 decoder 拖进 <s>(bos, token 0) 无限循环：
            # forced_bos 之后又多采一个 <s>，进入 OOD 的“全 <s>”状态，然后每步都自信地预测 <s>，
            # 一直到 max_new_tokens。结果每条 rollout 都解析不出框 -> reward==0 -> std==0 ->
            # advantage==0 -> 完全没有学习信号（静默地“训了个寂寞”；2026-05-25 引入 =0 后到本次
            # 修复之前的所有 GRPO run 都被它废掉了）。eval 的贪心/beam 不会中招，是因为 =3 会
            # 屏蔽重复的 3-gram、逼模型吐真内容；这里保持 =3 让 rollout 与 eval 生成一致。
            # n-gram 屏蔽只挡 3-gram 重复（正常检测输出根本不会触发），且不进入重算的
            # logp/ratio，所以对 on-policy 的影响可忽略。
            no_repeat_ngram_size=3,
        )
        unwrapped_for_gen = model.module if hasattr(model, "module") else model
        was_training = unwrapped_for_gen.training
        # `generate` itself is fine in train(); we only flip it to be safe re. dropout in attention.
        unwrapped_for_gen.eval()
        with torch.no_grad():
            # image encoding (incl. ModalityFFN routing) runs once on the un-expanded
            # pixel_values before num_return_sequences expands the decoder, so modality
            # here is the per-image label for the B (un-expanded) items.
            gen_modality = self._policy_modality(batch_data, 1, device)
            if gen_modality is not None:
                processor_inputs = dict(processor_inputs)
                processor_inputs["modality"] = gen_modality
            generated_ids = unwrapped_for_gen.generate(**processor_inputs, **gen_kwargs)
        if was_training:
            unwrapped_for_gen.train()

        # 3. decode and compute rewards
        generated_texts = self.processor.tokenizer.batch_decode(
            generated_ids, skip_special_tokens=False
        )
        rewards, flat_rewards, reward_geoms = self._compute_rewards(
            generated_texts, batch_data, image_sizes, G
        )
        rewards = rewards.to(device=device, dtype=torch.float32)

        # 4. group-normalized advantages; zero out groups with no variance
        mean_r = rewards.mean(dim=1, keepdim=True)
        std_r = rewards.std(dim=1, unbiased=False, keepdim=True)
        # Variance floor: besides exact ties (std <= eps), also mask groups whose
        # std is below the floor — their reward spread is metric noise (a box off
        # by a pixel), and dividing by a tiny std would blow it up to a +/-1-scale
        # advantage, pushing the policy on noise exactly where it is already good.
        active_mask = (std_r > max(self.adv_std_eps, self.adv_std_floor)).float()
        advantages = (rewards - mean_r) / (std_r + self.adv_std_eps)
        advantages = advantages * active_mask  # (B, G)
        advantages_flat = advantages.reshape(-1)  # (B*G,)

        # 5. policy + ref forward to get per-token logprobs of the generated tokens
        expanded_inputs = self._expand_encoder_inputs(processor_inputs, G)
        expanded_modality = self._policy_modality(batch_data, G, device)

        policy_logp = self._policy_logprobs_no_dropout(
            model, expanded_inputs, generated_ids, modality=expanded_modality)  # grad
        ref_logp = self._compute_ref_logp(
            expanded_inputs, generated_ids, batch_data, G, device, dtype
        ).detach()

        # 6. token mask: skip pads only. The decoder_start position is
        # already dropped by the [:, 1:] slice; do NOT also filter by
        # decoder_start_token_id since it equals eos_token_id here (==2),
        # which would mask out every EOS (the stop signal).
        targets = generated_ids[:, 1:]
        token_mask = (targets != self.pad_token_id)
        token_mask = token_mask.to(policy_logp.dtype)

        # 7. PPO-style surrogate + k3 KL
        old_logp = policy_logp.detach()
        ratio = torch.exp(policy_logp - old_logp)
        adv_t = advantages_flat.unsqueeze(1).to(policy_logp.dtype)  # (B*G, 1) broadcasts on T
        surr1 = ratio * adv_t
        surr2 = torch.clamp(ratio, 1.0 - self.eps_clip, 1.0 + self.eps_clip) * adv_t
        pg_loss_t = -torch.minimum(surr1, surr2)

        # k3 KL 估计量 + 稳定化夹值（见 __init__）：夹 log-ratio 防 exp 溢出，
        # 夹单 token KL 上限防离群 token 主导。单教师 KL<0.3 时这俩夹值不触发。
        log_diff = (ref_logp - policy_logp).clamp(-self.kl_logratio_clip, self.kl_logratio_clip)
        kl_t = torch.exp(log_diff) - log_diff - 1.0
        kl_t = kl_t.clamp(min=0.0, max=self.kl_token_clip)

        per_token_loss = pg_loss_t + self.beta * kl_t

        # 8. masked reduction: per-sequence mean over valid tokens, then batch mean
        seq_token_sum = (per_token_loss * token_mask).sum(dim=1)
        seq_token_cnt = token_mask.sum(dim=1).clamp(min=1.0)
        seq_loss = seq_token_sum / seq_token_cnt  # (B*G,)

        # Drop sequences with no valid token at all (e.g. immediate EOS) from the average
        valid_seq = (token_mask.sum(dim=1) > 0).to(seq_loss.dtype)

        denom = valid_seq.sum().clamp(min=1.0)
        loss = (seq_loss * valid_seq).sum() / denom

        # 9. logging
        with torch.no_grad():
            mean_kl = ((kl_t * token_mask).sum() / token_mask.sum().clamp(min=1.0)).item()
            mean_pg = ((pg_loss_t * token_mask).sum() / token_mask.sum().clamp(min=1.0)).item()
            log_dict = {
                "grpo/loss": loss.item(),
                "grpo/pg_loss": mean_pg,
                "grpo/kl": mean_kl,
                "grpo/reward_mean": rewards.mean().item(),
                "grpo/reward_std": rewards.std(unbiased=False).item(),
                "grpo/active_group_frac": active_mask.mean().item(),
            }
            if self.reward_geom == "sar_diou" and reward_geoms:
                log_dict["grpo/diou_item_frac"] = (
                    sum(g == "diou" for g in reward_geoms) / len(reward_geoms)
                )
            if self.log_reward_samples and self._is_rank0():
                # Render as a short string so loggers (wandb, csv) don't
                # choke on nested-list metric values.
                rendered = "; ".join(
                    "[" + ", ".join(f"{r:.3f}" for r in row) + "]"
                    for row in flat_rewards
                )
                log_dict["grpo/rewards_str"] = rendered
            self.log(log_dict)

        return (loss, None) if return_outputs else loss


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def train():
    model_args, data_args, training_args = parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if local_rank >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    if training_args.full_determinism:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    print("[GRPO] initializing policy model...")
    model, processor = initialize_model_and_processor(model_args, training_args)

    print("[GRPO] creating reference model (deep copy, frozen)...")
    ref_model = copy.deepcopy(model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    print("[GRPO] building dataset...")
    train_dataset = ReferenceGuidedGRPODataset(
        processor=processor,
        data_args=data_args,
        visual_prompt_type=data_args.visual_prompt_type,
    )

    trainer = GRPOTrainer(
        model=model,
        ref_model=ref_model,
        processor=processor,
        tokenizer=processor.tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=train_dataset.collate_fn,
        callbacks=[DatasetResetCallback(train_dataset)],
        model_args=model_args,
        data_args=data_args,
        training_args=training_args,
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_final_model()


if __name__ == "__main__":
    train()
