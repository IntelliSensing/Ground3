import os
import ast
import json
import math
import random
from PIL import Image, ImageDraw

import torch
from torch.utils.data import Dataset
from .models import Florence2Processor
from .models.florence2.modeling_florence2 import shift_tokens_right

import numpy as np
from pycocotools import mask as maskUtils

random.seed(42)


def _array_to_rgb_image(arr):
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim == 3 and arr.shape[-1] > 3:
        arr = arr[..., :3]

    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, (1, 99))
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    if hi > lo:
        arr = (arr - lo) / (hi - lo)
    arr = np.clip(arr, 0.0, 1.0)
    arr = (arr * 255.0).astype(np.uint8)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return Image.fromarray(arr).convert("RGB")


def _cv2_imread_silent(path):
    """cv2.imread with C-level stderr suppressed (e.g. libtiff GeoTIFF tag warnings)."""
    import cv2
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_stderr = os.dup(2)
    os.dup2(devnull_fd, 2)
    try:
        return cv2.imread(path, cv2.IMREAD_UNCHANGED)
    finally:
        os.dup2(saved_stderr, 2)
        os.close(saved_stderr)
        os.close(devnull_fd)


def _load_rgb_image(image_path):
    """Load normal images or high-bit TIFFs as PIL RGB for the Florence processor."""
    try:
        with Image.open(image_path) as img:
            if img.mode in ("RGB", "RGBA", "L", "P"):
                return img.convert("RGB")
            return _array_to_rgb_image(np.asarray(img))
    except Exception as pil_error:
        try:
            arr = _cv2_imread_silent(image_path)
        except Exception:
            arr = None
        if arr is None:
            raise pil_error
        return _array_to_rgb_image(arr)



class VisPromptSFTDataset(Dataset):
    def __init__(self, processor, data_args, model=None, visual_prompt_type="bbox", category_prompt=False, use_contrastive=False):
        super(VisPromptSFTDataset, self).__init__()
        self.data_args = data_args
        self.processor = processor
        self.category_prompt = category_prompt
        self.use_contrastive = use_contrastive  # 是否使用 contrastive learning（在模型中处理）
        if category_prompt:
            self.prompt = Florence2Processor.task_prompts_with_input['<VISUAL_PROMPT_WITH_CATEGORY_TO_OD>']
        else:
            self.prompt = Florence2Processor.task_prompts_without_inputs['<VISUAL_PROMPT_TO_OD>']
        if visual_prompt_type in ["bbox", "point", "mask", "random", "all", "crop"]:
            self.visual_prompt_type = visual_prompt_type
        else:
            raise ValueError("visual_prompt must be one of ['bbox', 'point', 'mask', 'random', 'all', 'crop']")

        # 解析排除类别（用于 zero-shot 实验）
        raw_exclude = getattr(data_args, 'exclude_classes', None)
        if raw_exclude:
            self.exclude_classes = set(c.strip().lower() for c in raw_exclude.split(','))
        else:
            self.exclude_classes = set()

        if self.data_args.dataset_mode == "single":
            assert len(data_args.data_path) == 1, "data_path should have only one element in single mode."
            assert len(data_args.image_folder) == 1, "image_folder should have only one element in single mode."
            self.list_data_dict = json.load(open(data_args.data_path[0], "r"))
            for data_dict in self.list_data_dict:
                data_dict["image_folder"] = data_args.image_folder[0]
        else:
            self.deal_with_multidataset_mode()

        if self.exclude_classes:
            self._filter_excluded_classes()

        if data_args.language_model_max_length is not None:
            self.max_length = data_args.language_model_max_length
        else:
            self.max_length = 1024

        if model is not None:
            model_class = type(model).__name__
            if model_class == "Florence2ForConditionalGeneration":
                self.decoder_start_token_id = model.config.text_config.decoder_start_token_id
                self.num_beams = model.config.text_config.num_beams
                self.pad_token_id = model.config.text_config.pad_token_id
                self.decoder_start_token = self.processor.tokenizer.decode(self.decoder_start_token_id)
                self.decoder_second_token = self.processor.tokenizer.decode(0)

    def deal_with_multidataset_mode(self, epoch=0):
        # concat / balanced concat
        assert len(self.data_args.data_path) == len(
            self.data_args.image_folder), "data_path and image_folder should have the same length."
        if self.data_args.dataset_mode == "concat":
            if not hasattr(self, "list_data_dict"):
                self.list_data_dict = []
                for data_path, image_folder in zip(self.data_args.data_path, self.data_args.image_folder):
                    list_data_dict = json.load(open(data_path, "r"))
                    for data_dict in list_data_dict:
                        data_dict["image_folder"] = image_folder
                    self.list_data_dict.extend(list_data_dict)

        elif self.data_args.dataset_mode == "balanced concat":
            if not (
                    hasattr(self, "balanced_subsets") and \
                    hasattr(self, "dummy_dataset_len") and \
                    hasattr(self, "dummy_subset_len")
            ):
                subsets = []
                for data_path, image_folder in zip(self.data_args.data_path, self.data_args.image_folder):
                    list_data_dict = json.load(open(data_path, "r"))
                    for data_dict in list_data_dict:
                        data_dict["image_folder"] = image_folder
                    subsets.append(list_data_dict)

                len_subset = [len(subset) for subset in subsets]
                self.dummy_dataset_len = sum(len_subset)
                self.dummy_subset_len = math.ceil(self.dummy_dataset_len / len(subsets))

                subsets = [subset * math.ceil(self.dummy_subset_len / len(subset)) for subset in subsets]
                self.balanced_subsets = subsets

            print(f"making list_data_dict with seed {epoch}")
            rnd = random.Random(epoch)
            self.list_data_dict = []
            for subset in self.balanced_subsets:
                self.list_data_dict.extend(rnd.sample(subset, self.dummy_subset_len))
            rnd.shuffle(self.list_data_dict)
            self.list_data_dict = self.list_data_dict[:self.dummy_dataset_len]
        elif self.data_args.dataset_mode == "single":
            pass
        else:
            raise ValueError(f"dataset_mode={self.data_args.dataset_mode} is not supported.")

    def _filter_excluded_classes(self):
        """过滤掉包含排除类别的样本（用于 zero-shot 实验）"""
        def _keep(d):
            return not any(c.lower() in self.exclude_classes
                           for c in d.get("visual_prompt", {}).get("prompt_class", []))

        before = len(self.list_data_dict)
        self.list_data_dict = [d for d in self.list_data_dict if _keep(d)]
        print(f"[exclude_classes] Filtered {before - len(self.list_data_dict)} samples, "
              f"{len(self.list_data_dict)} remaining. Excluded: {self.exclude_classes}")

        # balanced concat 模式下也要过滤 balanced_subsets，确保 epoch reset 时不会重新引入排除类别
        if hasattr(self, "balanced_subsets"):
            for i, subset in enumerate(self.balanced_subsets):
                before_sub = len(subset)
                self.balanced_subsets[i] = [d for d in subset if _keep(d)]
                print(f"  subset[{i}]: {before_sub} -> {len(self.balanced_subsets[i])}")

    def render_visual_prompt(self, visual_prompt_dict, visual_prompt_type):
        """
        从 visual_prompt dict（如 JSON 的 visual_prompt 字段）生成叠加提示后的图像（PIL RGB）。
        Args:
            visual_prompt_dict (dict): 包含 image_path, bbox_prompt, point_prompt, mask_prompt, width, height 等字段
            visual_prompt_type (str): "bbox" / "point" / "mask" / "random" / "all"

        Returns:
            PIL.Image: 带提示叠加的 RGB 图像
        """

        # 如果是 random 模式，检查可用的类型并随机选一个
        if visual_prompt_type == "random":
            available_types = []
            if visual_prompt_dict.get("bbox_prompt") is not None:
                available_types.append("bbox")
            if visual_prompt_dict.get("point_prompt") is not None:
                available_types.append("point")
            if visual_prompt_dict.get("mask_prompt") is not None:
                available_types.append("mask")

            if available_types:
                visual_prompt_type = random.choice(available_types)
                # print(f"[VisPrompt] visual_prompt_type={visual_prompt_type}")
            else:
                visual_prompt_type = "bbox"

        reference_img_path = visual_prompt_dict.get("image_path")
        if reference_img_path is None:
            raise ValueError("visual_prompt dict 中没有 image_path 字段")

        # 以 RGBA 模式打开图像（为了叠加透明 overlay）
        img = Image.open(reference_img_path).convert("RGBA")
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay, "RGBA")

        # mask 提示
        if visual_prompt_type == "mask" and visual_prompt_dict.get("mask_prompt"):
            for mk in visual_prompt_dict["mask_prompt"]:
                if mk is None:
                    continue
                # 有些 mk["counts"] 是 list，要处理
                if isinstance(mk.get("counts"), list):
                    mk["counts"] = mk["counts"][0]
                # 解码 rle → 二值 mask
                m = maskUtils.decode(mk).astype(bool)
                # 构造 RGBA mask overlay：红色通道 + alpha 通道
                mask_rgba = np.zeros((m.shape[0], m.shape[1], 4), dtype=np.uint8)
                mask_rgba[..., 0] = 255  # 红色通道
                mask_rgba[..., 3] = (m * 128).astype(np.uint8)  # alpha: 半透明
                mask_img = Image.fromarray(mask_rgba, mode="RGBA")
                overlay = Image.alpha_composite(overlay, mask_img)

        # bbox 提示
        if visual_prompt_type == "bbox" and visual_prompt_dict.get("bbox_prompt"):
            for bbox in visual_prompt_dict["bbox_prompt"]:
                if bbox is not None and len(bbox) == 4:
                    x1, y1, x2, y2 = bbox
                    draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0, 255), width=3)

        # point 提示
        if visual_prompt_type == "point" and visual_prompt_dict.get("point_prompt"):
            for pt in visual_prompt_dict["point_prompt"]:
                if pt is not None and len(pt) >= 2:
                    cx, cy = pt[0], pt[1]
                    draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(255, 0, 0, 204))

        # 合并 overlay 到图像上
        img = Image.alpha_composite(img, overlay)
        return img.convert("RGB")

    def crop_visual_prompt(self, visual_prompt_dict, expand_ratio=1.1):
        """根据第一个 bbox 裁剪参考图像，宽高各扩大 expand_ratio 倍"""
        reference_img_path = visual_prompt_dict.get("image_path")
        img = Image.open(reference_img_path).convert("RGB")
        w, h = img.size
        bbox_list = visual_prompt_dict.get("bbox_prompt", [])
        if not bbox_list:
            return img
        # 只取第一个有效 bbox
        bbox = bbox_list[0]
        if bbox is None or len(bbox) != 4:
            return img
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        new_bw, new_bh = bw * expand_ratio, bh * expand_ratio
        crop_x1 = max(0, int(cx - new_bw / 2))
        crop_y1 = max(0, int(cy - new_bh / 2))
        crop_x2 = min(w, int(cx + new_bw / 2))
        crop_y2 = min(h, int(cy + new_bh / 2))
        return img.crop((crop_x1, crop_y1, crop_x2, crop_y2))

    def join_categories(self, cats):
        if len(cats) == 1:
            return cats[0]
        elif len(cats) == 2:
            return f"{cats[0]} and {cats[1]}"
        else:
            return ", ".join(cats[:-1]) + f", and {cats[-1]}"

    def __len__(self):
        return len(self.list_data_dict)

    def __getitem__(self, i):
        data = self.list_data_dict[i]
        pil_imgs = []
        if self.visual_prompt_type == "crop":
            reference_img = self.crop_visual_prompt(data["visual_prompt"])
        else:
            reference_img = self.render_visual_prompt(data["visual_prompt"], self.visual_prompt_type)
        target_img = Image.open(data["file_name"]).convert('RGB')
        pil_imgs.append(reference_img)
        pil_imgs.append(target_img)
        response = data["response"]
        if self.visual_prompt_type == "crop":
            category_str = data["visual_prompt"]["prompt_class"][0]
        else:
            category_str = self.join_categories(data["visual_prompt"]["prompt_class"])
        if self.category_prompt:
            input = self.prompt.format(input=category_str)
        else:
            input = self.prompt
        if self.data_args.response_format == "allseeing":
            response = self.florence2fmt_to_allseeingfmt(response)
        return pil_imgs, input, response

    def collate_fn(self, batch_data):
        model_type = self.data_args.model_type

        collate_fn_name = f"_collate_fn_{model_type}"
        if hasattr(self, collate_fn_name):
            return getattr(self, collate_fn_name)(batch_data)
        else:
            raise ValueError(f"model_type={self.data_args.model_type} is not supported.")

    def _collate_fn_florence2(self, batch_data):
        if len(batch_data[0]) == 4:
            pil_imgs, inputs, responses, modalities = zip(*batch_data)
        else:
            pil_imgs, inputs, responses = zip(*batch_data)
            modalities = None

        encoder_inputs = self.processor(
            text=inputs,
            images=pil_imgs,
            return_tensors="pt",
            padding=True,
        )

        response_prefix = self.decoder_second_token * max(0, self.num_beams - 2)
        responses = [response_prefix + response for response in responses]
        decoder_inputs = self.processor.tokenizer(
            text=responses,
            return_tensors="pt",
            padding="longest",
            padding_side="right",
            truncation=True,
            return_token_type_ids=False,
            max_length=self.max_length,
        )

        labels = decoder_inputs["input_ids"][:, 1:]  # exclude bos tokens
        decoder_attention_mask = decoder_inputs["attention_mask"]
        labels.masked_fill_(~decoder_attention_mask.bool()[:, 1:], -100)
        labels = labels.contiguous()
        decoder_attention_mask = decoder_attention_mask[
            :, :-1]  # treate the position of bos tokens as self.decoder_start_token_id
        decoder_input_ids = shift_tokens_right(
            labels,
            pad_token_id=self.pad_token_id,
            decoder_start_token_id=self.decoder_start_token_id
        )

        result = {
            "input_ids": encoder_inputs["input_ids"],
            "pixel_values": encoder_inputs["pixel_values"],
            "image_counts": encoder_inputs["image_counts"],
            "attention_mask": encoder_inputs["attention_mask"],
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": decoder_attention_mask,
            "labels": labels,
        }
        if modalities is not None:
            flat_modality = [m for per_sample in modalities for m in per_sample]
            result["modality"] = torch.tensor(flat_modality, dtype=torch.long)
        return result


    def florence2fmt_to_allseeingfmt(self, text):
        if not hasattr(self, "florence2_post_processor"):
            from .models import Florence2PostProcesser
            self.florence2_post_processor = Florence2PostProcesser(tokenizer=self.processor.tokenizer)
        task_answer_post_processing_type = "description_with_bboxes"

        task_answer = self.florence2_post_processor(
            text=text,
            image_size=(1000, 1000),
            parse_tasks=task_answer_post_processing_type,
        )[task_answer_post_processing_type]

        # print("task_answer:", task_answer)
        # 按类别聚合 bbox
        bboxes_by_label = {}
        for result in task_answer:
            label = result['cat_name']
            bbox = [int(value - 0.5) for value in result['bbox']]  # 处理坐标

            if label not in bboxes_by_label:
                bboxes_by_label[label] = []
            bboxes_by_label[label].append(bbox)
        # 构造输出：每个 label 一个 <ref>，所有 bbox 放在一个 <box> 里
        new_text = ""
        for label, bboxes in bboxes_by_label.items():
            new_text += f"<ref>{label}</ref><box>{bboxes}</box>"
        return new_text


class ReferenceGuidedDataset(VisPromptSFTDataset):
    """
    在 VisPromptSFTDataset 的基础上，随机选择提示方式：
      - 只有视觉提示（目标图 + 参考图）
      - 只有文本提示（目标图 + 类别文本）
      - 视觉 + 文本提示都有（目标图 + 参考图 + 类别文本）
    目标图始终在第一张。
    """
    MODE_VISUAL = "visual"
    MODE_TEXT = "text"
    MODE_BOTH = "both"

    def __init__(self, processor, data_args, model=None, visual_prompt_type="bbox"):
        super(ReferenceGuidedDataset, self).__init__(
            processor=processor,
            data_args=data_args,
            model=model,
            visual_prompt_type=visual_prompt_type,
        )
        self.prompt_template = Florence2Processor.task_prompts_with_input['<REFERENCE_GUIDED_TO_OD>']
        # 解析 visual,text,both 采样权重
        raw = getattr(data_args, 'mode_weights', '2,2,1')
        self.mode_weights = [float(w) for w in raw.split(',')]

    def _build_reference_str(self, mode, category_str):
        """根据模式动态构建 {input} 的内容"""
        if mode == self.MODE_VISUAL:
            return "The target category is highlighted by a red visual prompt in the second image."
        elif mode == self.MODE_TEXT:
            return f"The prompted category is {category_str}."
        else:  # both
            return f"The target category is highlighted by a red visual prompt in the second image, and the prompted category is {category_str}."

    def __getitem__(self, i):
        data = self.list_data_dict[i]

        mode = random.choices(
            [self.MODE_VISUAL, self.MODE_TEXT, self.MODE_BOTH],
            weights=self.mode_weights,
            k=1
        )[0]
        # print(f"[ReferenceGuided] sample={i}, mode={mode}")

        target_img = Image.open(data["file_name"]).convert('RGB')
        if self.visual_prompt_type == "crop":
            category_str = data["visual_prompt"]["prompt_class"][0]
        else:
            category_str = self.join_categories(data["visual_prompt"]["prompt_class"])

        pil_imgs = [target_img]  # 目标图始终在第一张
        # per-image modality：按来源路径判断，含 SARDet → SAR(1)，其余 → OPT(0)。
        # 与 pil_imgs 顺序对齐，供 vision tower 的双 FFN 按模态硬路由。
        def _modality_of(path):
            return 1 if (path and "SARDet" in path) else 0
        modalities = [_modality_of(data["file_name"])]

        if mode in (self.MODE_VISUAL, self.MODE_BOTH):
            # 有视觉提示：参考图放第二张
            if self.visual_prompt_type == "crop":
                reference_img = self.crop_visual_prompt(data["visual_prompt"])
            else:
                reference_img = self.render_visual_prompt(data["visual_prompt"], self.visual_prompt_type)
            pil_imgs.append(reference_img)
            modalities.append(_modality_of(data["visual_prompt"].get("image_path", "")))

        response = data["response"]

        reference_str = self._build_reference_str(mode, category_str)
        input = self.prompt_template.format(input=reference_str)

        if self.data_args.response_format == "allseeing":
            response = self.florence2fmt_to_allseeingfmt(response)

        return pil_imgs, input, response, modalities


class OptSarPairDataset(Dataset):
    """Paired OPT/SAR images used only for visual feature alignment loss."""

    def __init__(self, manifest_path, source=None, max_samples=None, processor=None):
        super(OptSarPairDataset, self).__init__()
        self.manifest_path = manifest_path
        self.source = source
        self.processor = processor
        self.manifest_root = os.path.dirname(os.path.abspath(manifest_path))
        raw = json.load(open(manifest_path, "r"))
        samples = raw.get("samples", raw) if isinstance(raw, dict) else raw
        if not isinstance(samples, list):
            raise ValueError(f"OPT-SAR manifest must be a list or a dict with 'samples': {manifest_path}")

        self.samples = []
        for item in samples:
            if source is not None and item.get("source") != source:
                continue
            opt_path = item.get("opt_path") or item.get("optical_path") or item.get("rgb_path")
            sar_path = item.get("sar_path")
            if opt_path is None or sar_path is None:
                continue
            opt_path = self._resolve_path(opt_path)
            sar_path = self._resolve_path(sar_path)
            if not (os.path.isfile(opt_path) and os.path.isfile(sar_path)):
                continue
            new_item = dict(item)
            new_item["opt_path"] = opt_path
            new_item["sar_path"] = sar_path
            self.samples.append(new_item)

        if max_samples is not None and max_samples > 0 and max_samples < len(self.samples):
            self.samples = random.Random(42).sample(self.samples, max_samples)
        print(f"[OPT-SAR] loaded {len(self.samples)} pairs")

    def _resolve_path(self, path):
        path = os.path.expanduser(path)
        if os.path.isabs(path):
            return path
        return os.path.join(self.manifest_root, path)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        sample = self.samples[i]
        sample_id = sample.get("id", os.path.splitext(os.path.basename(sample["opt_path"]))[0])
        opt_image = _load_rgb_image(sample["opt_path"])
        sar_image = _load_rgb_image(sample["sar_path"])
        if self.processor is not None:
            # Run image preprocessing in the worker process to offload CPU work from the main process.
            pixel_values = self.processor.image_processor(
                [opt_image, sar_image], return_tensors="pt",
            )["pixel_values"]  # (2, C, H, W)
            return {"sample_type": "opt_sar_pair", "id": sample_id, "pixel_values": pixel_values}
        return {
            "sample_type": "opt_sar_pair",
            "id": sample_id,
            "opt_image": opt_image,
            "sar_image": sar_image,
        }


class MixedSFTOptSarDataset(Dataset):
    """Mix normal SFT samples and OPT/SAR alignment samples in the same loader."""

    def __init__(
        self,
        sft_dataset,
        processor,
        manifest_path,
        opt_sar_mix_ratio=0.25,
        opt_sar_source=None,
        opt_sar_max_samples=None,
        per_step_align=False,
        align_pairs_per_device=1,
        per_device_batch_size=1,
    ):
        super(MixedSFTOptSarDataset, self).__init__()
        self.sft_dataset = sft_dataset
        self.processor = processor
        self.opt_sar_dataset = OptSarPairDataset(
            manifest_path=manifest_path,
            source=opt_sar_source,
            max_samples=opt_sar_max_samples,
            processor=processor,
        )
        self.opt_sar_mix_ratio = opt_sar_mix_ratio
        # per_step_align: align 作为独立数据条目（方案 B），由 ModalityInterleaveSampler 调度。
        self.per_step_align = per_step_align
        # 每个 align 条目打包的对数：让一个 align micro-batch（per_device 个条目）凑够
        # align_pairs_per_device 对/卡 -> InfoNCE 负样本 ≈ world*align_pairs_per_device-1。
        # align 只过 DaViT、不过 LLM，显存富裕，可比 SFT 的 per_device batch 大很多。
        self.align_group_size = max(1, round(align_pairs_per_device / max(1, per_device_batch_size)))
        self._refresh_lengths(epoch=0)

    def _refresh_lengths(self, epoch=0):
        self.sft_len = len(self.sft_dataset)
        if self.sft_len == 0:
            raise ValueError("SFT dataset is empty; cannot build mixed SFT + OPT-SAR dataset.")
        pair_len = len(self.opt_sar_dataset)
        seed = 42 + int(epoch)
        if pair_len == 0 or self.opt_sar_mix_ratio <= 0 or self.per_step_align:
            self.opt_sar_epoch_len = 0
            self.opt_sar_indices = []
            self.opt_sar_position_to_indices = {}
            candidate_len = 0
        else:
            self.opt_sar_epoch_len = math.ceil(self.sft_len * self.opt_sar_mix_ratio)
            rnd = random.Random(seed)
            repeats = math.ceil(self.opt_sar_epoch_len / pair_len)
            candidate_indices = list(range(pair_len)) * repeats
            candidate_len = len(candidate_indices)
            self.opt_sar_indices = rnd.sample(candidate_indices, self.opt_sar_epoch_len)
            position_repeats = math.ceil(self.opt_sar_epoch_len / self.sft_len)
            candidate_positions = list(range(self.sft_len)) * position_repeats
            opt_sar_positions = rnd.sample(candidate_positions, self.opt_sar_epoch_len)
            self.opt_sar_position_to_indices = {}
            for pos, pair_idx in zip(opt_sar_positions, self.opt_sar_indices):
                self.opt_sar_position_to_indices.setdefault(pos, []).append(pair_idx)
        self.total_len = self.sft_len
        self.align_count = 0
        self.pair_len = pair_len
        if self.per_step_align and pair_len > 0 and 0.0 < self.opt_sar_mix_ratio < 1.0:
            # align 作为独立数据条目计入长度，占总 micro-batch 的 mix_ratio 比例（一开始算死）。
            #   index [0, sft_len)            -> SFT 条目
            #   index [sft_len, sft_len+align_count) -> align 条目（一对 OPT-SAR）
            # 于是总步数 = (sft_len+align_count)/(world*bs*GA)*epoch，天然含 align 份额；
            # SFT 全训不丢、align 净增不挤。
            r = self.opt_sar_mix_ratio
            self.align_count = math.ceil(self.sft_len * r / (1.0 - r))
            self.total_len = self.sft_len + self.align_count
            # pair 池 epoch 级洗牌：__getitem__ 经 pair_perm 间接取 pair，使每个 align 条目
            # 打包的 group 内同伴每个 epoch 都不同（manifest 按数据源/区域顺序排列，
            # 不洗的话组内负样本永远是同源相邻区域 -> 相关性高/近似假负样本）。
            perm_rnd = random.Random(seed)
            self.pair_perm = list(range(pair_len))
            perm_rnd.shuffle(self.pair_perm)
        mode = "per-step (interleaved dataset)" if self.per_step_align else "scattered"
        print(f"[MixedSFT+OPT-SAR] sft={self.sft_len}, align={self.align_count}, total={self.total_len}, loaded_pairs={pair_len}, seed={seed}, mode={mode}")

    def deal_with_multidataset_mode(self, epoch=0):
        if hasattr(self.sft_dataset, "deal_with_multidataset_mode"):
            self.sft_dataset.deal_with_multidataset_mode(epoch)
        self._refresh_lengths(epoch=epoch)

    def __len__(self):
        return self.total_len

    def __getitem__(self, i):
        if self.per_step_align:
            # 方案 B：index < sft_len 是 SFT 条目，否则是 align 条目（打包 align_group_size 对）。
            if i < self.sft_len:
                return self.sft_dataset[i]
            base = (i - self.sft_len) * self.align_group_size
            pvs = torch.stack([
                self.opt_sar_dataset[self.pair_perm[(base + k) % self.pair_len]]["pixel_values"]
                for k in range(self.align_group_size)
            ])  # (group_size, 2, C, H, W)
            return {"sample_type": "opt_sar_group", "pixel_values": pvs}

        sft_idx = i % self.sft_len
        sft_item = self.sft_dataset[sft_idx]
        pair_indices = self.opt_sar_position_to_indices.get(sft_idx, [])
        if not pair_indices:
            return sft_item
        return {
            "sample_type": "sft_with_opt_sar_pair",
            "sft": sft_item,
            "opt_sar_pairs": [self.opt_sar_dataset[pair_idx] for pair_idx in pair_indices],
        }

    def collate_fn(self, batch_data):
        sft_batch = []
        opt_sar_batch = []
        group_batch = []
        for item in batch_data:
            if isinstance(item, dict) and item.get("sample_type") == "opt_sar_group":
                group_batch.append(item)
            elif isinstance(item, dict) and item.get("sample_type") == "opt_sar_pair":
                opt_sar_batch.append(item)
            elif isinstance(item, dict) and item.get("sample_type") == "sft_with_opt_sar_pair":
                sft_batch.append(item["sft"])
                opt_sar_batch.extend(item["opt_sar_pairs"])
            else:
                sft_batch.append(item)

        batch = {}
        if sft_batch:
            batch["sft_inputs"] = self.sft_dataset.collate_fn(sft_batch)
        if group_batch:
            # 方案 B：每个 align 条目是 (group_size,2,C,H,W)，一个 align micro-batch 展平成
            # (per_device*group_size, 2, C, H, W) 对 -> InfoNCE 一次看到这么多对（多负样本）。
            pvs = torch.stack([it["pixel_values"] for it in group_batch])  # (B, G, 2, C, H, W)
            batch["opt_sar_pixel_values"] = pvs.reshape(-1, *pvs.shape[2:])  # (B*G, 2, C, H, W)
        elif opt_sar_batch:
            ids = [item["id"] for item in opt_sar_batch]
            if "pixel_values" in opt_sar_batch[0]:
                # Tensors pre-computed in worker processes; just stack them.
                pixel_values = torch.stack([item["pixel_values"] for item in opt_sar_batch])  # (B, 2, C, H, W)
            else:
                images = []
                for item in opt_sar_batch:
                    images.extend([item["opt_image"], item["sar_image"]])
                pv = self.processor.image_processor(images, return_tensors="pt")["pixel_values"]
                pixel_values = pv.reshape(len(opt_sar_batch), 2, *pv.shape[1:])
            batch["opt_sar_pixel_values"] = pixel_values
            batch["opt_sar_ids"] = ids
        return batch


class ModalityInterleaveSampler(torch.utils.data.Sampler):
    """方案 B 的调度器：产出全局 index 流，使每 (block = world_size * batch_size) 个连续 index
    同一类型（全 SFT 或全 align），块间按 align 占比用累加器均匀交错。

    配合 accelerate 的按-batch 分发（全局第 k 个 batch 给 rank k%world），同一个训练 step 的
    world 个 batch 恰好来自同一个 block -> 各卡同时拿到同类型 micro-batch：
      * micro-batch 纯净（要么全 SFT、要么全 align）-> alignment-only 省显存
      * 各卡同步同类型 -> DeepSpeed 梯度同步不会错位、不死锁
    seed+epoch 决定打乱，可复现。
    """

    def __init__(self, sft_len, align_count, world_size, batch_size, seed=42):
        self.sft_len = int(sft_len)
        self.align_count = int(align_count)
        self.block = max(1, int(world_size) * int(batch_size))
        self.seed = int(seed)
        self.epoch = 0
        self.n_sft_blocks = self.sft_len // self.block
        self.n_align_blocks = self.align_count // self.block
        self._length = (self.n_sft_blocks + self.n_align_blocks) * self.block

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self._length

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        sft_perm = torch.randperm(self.sft_len, generator=g).tolist()[: self.n_sft_blocks * self.block]
        align_perm = (torch.randperm(self.align_count, generator=g) + self.sft_len).tolist()[
            : self.n_align_blocks * self.block
        ]

        # 用累加器（Bresenham）把 n_align_blocks 个 align 块均匀插入 n_sft_blocks 个 SFT 块之间。
        n_s, n_a = self.n_sft_blocks, self.n_align_blocks
        total = n_s + n_a
        r = (n_a / total) if total > 0 else 0.0
        types = []
        acc = 0.0
        a_left, s_left = n_a, n_s
        for _ in range(total):
            acc += r
            if acc >= 1.0 and a_left > 0:
                acc -= 1.0
                types.append("a")
                a_left -= 1
            elif s_left > 0:
                types.append("s")
                s_left -= 1
            else:  # SFT 块用完，剩下的都是 align
                types.append("a")
                a_left -= 1

        out = []
        si = ai = 0
        for t in types:
            if t == "a":
                out.extend(align_perm[ai * self.block:(ai + 1) * self.block])
                ai += 1
            else:
                out.extend(sft_perm[si * self.block:(si + 1) * self.block])
                si += 1
        return iter(out)


