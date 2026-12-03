"""
Reference Token 压缩消融实验 (Single / Multi Reference)
对同一模型，依次以不同 ref_global_tokens / ref_spatial_tokens 运行 visual 模式推理（region 模式 spatial 数量动态），
可选跑一次 text 模式推理（与压缩参数无关），
最终输出完整 breakdown 汇总表格。

默认使用单个视觉提示和单个类别标签（Single Reference），
加 --multi 使用全部视觉提示和全部类别标签（Multi Reference）。

ref_global_tokens: 是否保留 global token（0=不要, 1=保留）
ref_spatial_tokens: 保留的 spatial token 数（0=不要, >=总数=全部保留）

用法:
    python -m lmmrotate.inference_compress_ablation              # Single, 只跑 Visual
    python -m lmmrotate.inference_compress_ablation --text        # Single, 同时跑 Text
    python -m lmmrotate.inference_compress_ablation --multi       # Multi, 只跑 Visual
    python -m lmmrotate.inference_compress_ablation --multi --text # Multi, 同时跑 Text
"""
import os
import sys
import json

import argparse
import torch
import numpy as np

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.manual_seed(42)
from rapidfuzz import process
from collections import defaultdict
from tqdm import tqdm
from PIL import Image, ImageDraw
from pycocotools import mask as maskUtils
from lmmrotate.models import get_inferencer


class Tee:
    """同时写入终端和文件"""
    def __init__(self, filepath, mode="w"):
        self.file = open(filepath, mode)
        self.stdout = sys.stdout
    def write(self, msg):
        self.stdout.write(msg)
        self.file.write(msg)
    def flush(self):
        self.stdout.flush()
        self.file.flush()
    def close(self):
        self.file.close()


try:
    from torch.utils.flop_counter import FlopCounterMode
    HAS_FLOP_COUNTER = True
except ImportError:
    HAS_FLOP_COUNTER = False

IN_DOMAIN_PAIRS = ["DIOR-DIOR", "DOTA-DOTA"]
CROSS_DOMAIN_PAIRS = ["DIOR-DOTA", "DOTA-DIOR"]

# model 和 device 保留为全局运行时状态
model = None
device = "cuda" if torch.cuda.is_available() else "cpu"

# ===================== 工具函数 =====================

def join_categories(cats):
    if not cats:
        return "unknown object"
    if len(cats) == 1:
        return cats[0]
    elif len(cats) == 2:
        return f"{cats[0]} and {cats[1]}"
    else:
        return ", ".join(cats[:-1]) + f", and {cats[-1]}"


def render_visual_prompt(img_A_path, bbox_prompt=None, point_prompt=None,
                         mask_prompt=None, visual_prompt_type=None):
    img = Image.open(img_A_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    if visual_prompt_type in ("mask", "all") and mask_prompt:
        for mk in mask_prompt:
            if mk is None:
                continue
            if isinstance(mk.get("counts"), list):
                mk["counts"] = mk["counts"][0]
            m = maskUtils.decode(mk).astype(bool)
            mask_rgba = np.zeros((m.shape[0], m.shape[1], 4), dtype=np.uint8)
            mask_rgba[..., 0] = 255
            mask_rgba[..., 3] = (m * 128)
            mask_img = Image.fromarray(mask_rgba, mode="RGBA")
            overlay = Image.alpha_composite(overlay, mask_img)

    if visual_prompt_type in ("bbox", "all") and bbox_prompt:
        for x1, y1, x2, y2 in bbox_prompt:
            draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0, 255), width=3)

    if visual_prompt_type in ("point", "all") and point_prompt:
        for cx, cy in point_prompt:
            draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(255, 0, 0, 204))

    img = Image.alpha_composite(img, overlay)
    return img.convert("RGB")


def iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0


def safe_rectangle(bbox):
    x1, y1, x2, y2 = bbox
    if x1 >= x2 or y1 >= y2:
        return None
    return [int(x1), int(y1), int(x2), int(y2)]


def match_predictions_to_groundtruth(gt_dict, pred_dict, iou_thresh=0.5):
    all_preds = [(cls, b) for cls, boxes in pred_dict.items() for b in boxes]
    all_gts = [(cls, b) for cls, boxes in gt_dict.items() for b in boxes]
    match_candidates = []
    for pi, (pc, pb) in enumerate(all_preds):
        for gi, (gc, gb) in enumerate(all_gts):
            if pc == gc:
                v = iou(pb, gb)
                if v >= iou_thresh:
                    match_candidates.append((v, pi, gi))
    match_candidates.sort(reverse=True, key=lambda x: x[0])
    matched_gt, matched_pred, match_dict = set(), set(), {}
    for v, pi, gi in match_candidates:
        if pi not in matched_pred and gi not in matched_gt:
            matched_pred.add(pi)
            matched_gt.add(gi)
            match_dict[pi] = gi
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    for pi, (pc, _) in enumerate(all_preds):
        if pi in match_dict:
            tp[pc] += 1
        else:
            fp[pc] += 1
    for gi, (gc, _) in enumerate(all_gts):
        if gi not in matched_gt:
            fn[gc] += 1
    return tp, fp, fn


def calc_metrics(tp_dict, fp_dict, fn_dict):
    all_R, all_P, all_F1 = [], [], []
    all_classes = set(list(tp_dict.keys()) + list(fp_dict.keys()) + list(fn_dict.keys()))
    for c in all_classes:
        tp_c, fp_c, fn_c = tp_dict[c], fp_dict[c], fn_dict[c]
        R = tp_c / (tp_c + fn_c + 1e-6)
        P = tp_c / (tp_c + fp_c + 1e-6)
        F1 = 2 * P * R / (P + R + 1e-6)
        all_R.append(R)
        all_P.append(P)
        all_F1.append(F1)
    if not all_F1:
        return 0.0, 0.0, 0.0
    return float(np.mean(all_R)), float(np.mean(all_P)), float(np.mean(all_F1))


def merge_dicts(*dicts):
    merged = defaultdict(int)
    for d in dicts:
        for k, v in d.items():
            merged[k] += v
    return merged


def load_model(model_ckpt_path):
    global model
    if model is None:
        print(f"Loading model on {device}...")
        model = get_inferencer(
            model_ckpt_path,
            device=device,
            attn_implementation="eager",
            task_prompt='<REFERENCE_GUIDED_TO_OD>',
        )
        model.load_model()
        print(f"Model loaded on {device}")
    return model


def set_compress_params(global_tokens, spatial_tokens, compress_mode):
    model.unwrapped_model.ref_global_tokens = global_tokens
    model.unwrapped_model.ref_spatial_tokens = spatial_tokens
    model.unwrapped_model.ref_compress_mode = compress_mode


def modality_of_path(path):
    """ModalityFFN 路由标签: 0=OPT, 1=SAR（与 inference_reference_guided.py 一致）。"""
    return 1 if path and "SARDet" in path else 0


def _prepare_inputs(images, text_input, ref_bboxes=None, modality=None):
    """准备模型输入，返回 (inputs, gen_kwargs, width, height)"""
    pil_imgs = []
    for img in images:
        if isinstance(img, str):
            img = Image.open(img).convert('RGB')
        pil_imgs.append(img)
    width, height = pil_imgs[0].width, pil_imgs[0].height

    prompt = model.task_prompt + (text_input or "")
    inputs = model.processor(text=prompt, images=[pil_imgs], return_tensors="pt")
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
              for k, v in inputs.items()}
    inputs = model.data_to_dtype(inputs)

    if ref_bboxes is not None:
        inputs["ref_bboxes"] = ref_bboxes

    # 硬路由必须带 per-image 模态标签，否则 ModalityFFN 默认全走 expert 0(OPT)，SAR 结果会掉
    if modality is not None:
        inputs["modality"] = torch.as_tensor(modality, dtype=torch.long, device=device)

    gen_kwargs = dict(
        max_length=model.max_length, early_stopping=False, do_sample=False,
        num_beams=3,
        eos_token_id=model.processor.tokenizer.eos_token_id,
        pad_token_id=model.processor.tokenizer.pad_token_id,
    )
    return inputs, gen_kwargs, width, height


def _run_generate(inputs, gen_kwargs, width, height):
    """执行一次推理，返回 ans_dict"""
    net = model.unwrapped_model
    try:
        with torch.no_grad():
            generated_ids = net.generate(**inputs, **gen_kwargs)
        generated_text = model.processor.tokenizer.batch_decode(
            generated_ids, skip_special_tokens=False)[0]
        parsed = model.florence2_processor.post_process_generation(
            generated_text, task=model.task_prompt,
            image_size=(width, height))
        ans_raw = parsed.get("<REFERENCE_GUIDED_TO_OD>")
        if ans_raw:
            return {"bboxes": ans_raw["bboxes"], "labels": ans_raw["labels"]}
        else:
            return {"bboxes": [], "labels": []}
    except Exception as e:
        print(f"    Error: {e}")
        return {"bboxes": [], "labels": []}


def infer_one_sample(images, text_input, count_flops=False, ref_bboxes=None, modality=None):
    """单样本推理，返回 (ans_dict, total_flops, llm_flops)。flops 仅在 count_flops=True 时计算，否则为 0。"""
    inputs, gen_kwargs, width, height = _prepare_inputs(images, text_input, ref_bboxes=ref_bboxes, modality=modality)
    if count_flops and HAS_FLOP_COUNTER:
        net = model.unwrapped_model
        try:
            # Phase 1: Vision encoding + merge
            flop_vision = FlopCounterMode(display=False)
            with torch.no_grad(), flop_vision:
                inputs_embeds = net.get_input_embeddings()(inputs["input_ids"])
                if "pixel_values" in inputs:
                    image_features, _ = net._encode_image(inputs["pixel_values"], modality=inputs.get("modality"))
                    sep_token_id = 51279  # <sep>
                    sep_embed = net.get_input_embeddings()(
                        torch.tensor([sep_token_id], device=image_features.device))
                    inputs_embeds, attention_mask = net._merge_input_ids_with_image_features(
                        image_features, inputs_embeds,
                        inputs.get("image_counts"), sep_embed, None,
                        ref_bboxes=inputs.get("ref_bboxes"))

            # Phase 2: LLM generate
            flop_llm = FlopCounterMode(display=False)
            with torch.no_grad(), flop_llm:
                generated_ids = net.language_model.generate(
                    input_ids=None, inputs_embeds=inputs_embeds, **gen_kwargs)

            vision_flops = flop_vision.get_total_flops()
            llm_flops = flop_llm.get_total_flops()
            total_flops = vision_flops + llm_flops

            generated_text = model.processor.tokenizer.batch_decode(
                generated_ids, skip_special_tokens=False)[0]
            parsed = model.florence2_processor.post_process_generation(
                generated_text, task=model.task_prompt,
                image_size=(width, height))
            ans_raw = parsed.get("<REFERENCE_GUIDED_TO_OD>")
            ans = {"bboxes": ans_raw["bboxes"], "labels": ans_raw["labels"]} if ans_raw else {"bboxes": [], "labels": []}
        except Exception as e:
            print(f"    Error: {e}")
            ans = {"bboxes": [], "labels": []}
            total_flops, llm_flops = 0, 0
        return ans, total_flops, llm_flops
    else:
        return _run_generate(inputs, gen_kwargs, width, height), 0, 0


def evaluate_answer(ans, gt_labels, gt_boxes, target_classes, iou_threshold):
    """单样本评估（统一多类别签名），返回 (tp, fp, fn) defaultdicts"""
    gt_dict_img = defaultdict(list)
    for cname, boxes in zip(gt_labels, gt_boxes):
        gt_dict_img[cname].extend(boxes)
    pred_dict_img = defaultdict(list)
    for box, cls in zip(ans["bboxes"], ans["labels"]):
        best_match, _, _ = process.extractOne(cls.lower(), target_classes)
        box_norm = safe_rectangle(box)
        if box_norm is not None:
            pred_dict_img[best_match].append(box_norm)
    return match_predictions_to_groundtruth(gt_dict_img, pred_dict_img, iou_threshold)


def accumulate(dst_tp, dst_fp, dst_fn, src_tp, src_fp, src_fn):
    for c in set(list(src_tp.keys()) + list(src_fp.keys()) + list(src_fn.keys())):
        dst_tp[c] += src_tp[c]
        dst_fp[c] += src_fp[c]
        dst_fn[c] += src_fn[c]


def compute_breakdowns(modal_tp, modal_fp, modal_fn,
                       pair_tp, pair_fp, pair_fn,
                       global_tp, global_fp, global_fn):
    """从 per-modal / per-pair 指标计算所有 breakdown，返回 dict[name] = (R, P, F1)"""
    res = {}

    in_tp = merge_dicts(*[pair_tp[p] for p in IN_DOMAIN_PAIRS if p in pair_tp])
    in_fp = merge_dicts(*[pair_fp[p] for p in IN_DOMAIN_PAIRS if p in pair_fp])
    in_fn = merge_dicts(*[pair_fn[p] for p in IN_DOMAIN_PAIRS if p in pair_fn])
    res["In-domain"] = calc_metrics(in_tp, in_fp, in_fn)

    cr_tp = merge_dicts(*[pair_tp[p] for p in CROSS_DOMAIN_PAIRS if p in pair_tp])
    cr_fp = merge_dicts(*[pair_fp[p] for p in CROSS_DOMAIN_PAIRS if p in pair_fp])
    cr_fn = merge_dicts(*[pair_fn[p] for p in CROSS_DOMAIN_PAIRS if p in pair_fn])
    res["Cross-domain"] = calc_metrics(cr_tp, cr_fp, cr_fn)

    res["OPT-OPT"] = calc_metrics(modal_tp["OPT-OPT"], modal_fp["OPT-OPT"], modal_fn["OPT-OPT"])
    for m in ["OPT-SAR", "SAR-OPT", "SAR-SAR"]:
        res[m] = calc_metrics(modal_tp[m], modal_fp[m], modal_fn[m])

    res["Overall"] = calc_metrics(global_tp, global_fp, global_fn)
    return res


# ===================== Visual 模式推理 =====================
def run_visual(dataset, multi, prompt_type, target_classes, iou_threshold, count_flops=False, compress_mode=None):
    """Visual 模式：全部数据推理，返回 (breakdown_dict, avg_gflops, avg_llm_gflops, avg_ref_tokens)"""
    modal_tp = defaultdict(lambda: defaultdict(int))
    modal_fp = defaultdict(lambda: defaultdict(int))
    modal_fn = defaultdict(lambda: defaultdict(int))
    pair_tp = defaultdict(lambda: defaultdict(int))
    pair_fp = defaultdict(lambda: defaultdict(int))
    pair_fn = defaultdict(lambda: defaultdict(int))
    global_tp, global_fp, global_fn = defaultdict(int), defaultdict(int), defaultdict(int)
    all_flops = []
    all_llm_flops = []
    all_ref_token_counts = []

    text_input = "The target category is highlighted by a red visual prompt in the second image."

    for orig_idx, item in tqdm(enumerate(dataset), total=len(dataset),
                               desc="  Visual", leave=False):
        main_image = item["file_name"]
        ref_image = item["visual_prompt"]["image_path"]
        if not os.path.exists(main_image) or not os.path.exists(ref_image):
            continue

        ref_box_raw = item["visual_prompt"].get("bbox_prompt")
        ref_point_raw = item["visual_prompt"].get("point_prompt")
        ref_mask_raw = item["visual_prompt"].get("mask_prompt")

        gt_boxes = item["label"]
        gt_labels = item["visual_prompt"]["prompt_class"]

        if multi:
            ref_box = ref_box_raw
            ref_point = ref_point_raw
            ref_mask = ref_mask_raw
            eval_labels = gt_labels
            eval_boxes = gt_boxes
        else:
            ref_box = [ref_box_raw[0]] if ref_box_raw and len(ref_box_raw) > 0 else None
            ref_point = [ref_point_raw[0]] if ref_point_raw and len(ref_point_raw) > 0 else None
            ref_mask = [ref_mask_raw[0]] if ref_mask_raw and len(ref_mask_raw) > 0 else None
            eval_labels = [gt_labels[0]] if gt_labels and len(gt_labels) > 0 else ["unknown"]
            eval_boxes = [gt_boxes[0]] if gt_boxes and len(gt_boxes) > 0 else [[]]

        modal_type = item.get("modal_type", "unknown")
        pair_type = item.get("pair_type", "unknown")

        img_main = Image.open(main_image).convert("RGB")
        ref_bboxes_input = None
        if compress_mode == "region":
            # region 模式：仍然渲染视觉提示（模型训练时看到的就是有提示的图），
            # 额外传入归一化 bbox 让模型按空间区域选择 token
            ref_img_raw = Image.open(ref_image).convert("RGB")
            ref_w, ref_h = ref_img_raw.width, ref_img_raw.height
            normalized_bboxes = []
            if ref_box:
                for x1, y1, x2, y2 in ref_box:
                    normalized_bboxes.append([x1 / ref_w, y1 / ref_h, x2 / ref_w, y2 / ref_h])
            ref_bboxes_input = [normalized_bboxes]  # batch of 1
        img_ref = render_visual_prompt(
            ref_image, bbox_prompt=ref_box, point_prompt=ref_point,
            mask_prompt=ref_mask, visual_prompt_type=prompt_type)
        images = [img_main, img_ref]
        modality = [modality_of_path(main_image), modality_of_path(ref_image)]

        ans, total_flops, llm_flops = infer_one_sample(images, text_input, count_flops=count_flops, ref_bboxes=ref_bboxes_input, modality=modality)
        if hasattr(model.unwrapped_model, '_last_ref_spatial_token_count'):
            all_ref_token_counts.append(model.unwrapped_model._last_ref_spatial_token_count)
        if total_flops > 0:
            all_flops.append(total_flops)
            all_llm_flops.append(llm_flops)

        tp_i, fp_i, fn_i = evaluate_answer(ans, eval_labels, eval_boxes, target_classes, iou_threshold)
        accumulate(global_tp, global_fp, global_fn, tp_i, fp_i, fn_i)
        accumulate(modal_tp[modal_type], modal_fp[modal_type], modal_fn[modal_type],
                   tp_i, fp_i, fn_i)
        accumulate(pair_tp[pair_type], pair_fp[pair_type], pair_fn[pair_type],
                   tp_i, fp_i, fn_i)

    avg_gflops = 0
    avg_llm_gflops = 0
    if all_flops:
        avg_gflops = sum(all_flops) / len(all_flops)
        avg_llm_gflops = sum(all_llm_flops) / len(all_llm_flops)
        print(f"  Avg FLOPs: {avg_gflops / 1e9:.2f} GFLOPs "
              f"(LLM: {avg_llm_gflops / 1e9:.2f} GFLOPs) over {len(all_flops)} samples "
              f"(min={min(all_flops)/1e9:.2f}, max={max(all_flops)/1e9:.2f})")

    avg_ref_tokens = sum(all_ref_token_counts) / len(all_ref_token_counts) if all_ref_token_counts else 0
    if all_ref_token_counts:
        print(f"  Avg Ref Spatial Tokens: {avg_ref_tokens:.1f} (min={min(all_ref_token_counts)}, max={max(all_ref_token_counts)}, +1 avg token always kept)")

    bd = compute_breakdowns(modal_tp, modal_fp, modal_fn,
                            pair_tp, pair_fp, pair_fn,
                            global_tp, global_fp, global_fn)
    return bd, avg_gflops, avg_llm_gflops, avg_ref_tokens


# ===================== Text 模式推理 =====================
def run_text(dataset, multi, target_classes, iou_threshold):
    """Text 模式：只跑 SAR-OPT / SAR-SAR 样本，返回 breakdown dict"""
    modal_tp = defaultdict(lambda: defaultdict(int))
    modal_fp = defaultdict(lambda: defaultdict(int))
    modal_fn = defaultdict(lambda: defaultdict(int))
    global_tp, global_fp, global_fn = defaultdict(int), defaultdict(int), defaultdict(int)

    modal_name_map = {"SAR-OPT": "TEXT-OPT", "SAR-SAR": "TEXT-SAR"}

    for orig_idx, item in tqdm(enumerate(dataset), total=len(dataset),
                               desc="  Text", leave=False):
        modal_type = item.get("modal_type", "unknown")
        if modal_type not in ("SAR-OPT", "SAR-SAR"):
            continue

        main_image = item["file_name"]
        if not os.path.exists(main_image):
            continue

        gt_boxes = item["label"]
        gt_labels = item["visual_prompt"]["prompt_class"]

        if multi:
            eval_labels = gt_labels
            eval_boxes = gt_boxes
        else:
            eval_labels = [gt_labels[0]] if gt_labels and len(gt_labels) > 0 else ["unknown"]
            eval_boxes = [gt_boxes[0]] if gt_boxes and len(gt_boxes) > 0 else [[]]

        display_modal = modal_name_map[modal_type]

        img_main = Image.open(main_image).convert("RGB")
        category_str = join_categories(eval_labels)
        text_input = f"The prompted category is {category_str}."
        images = [img_main]

        ans, _, _ = infer_one_sample(images, text_input, modality=[modality_of_path(main_image)])

        tp_i, fp_i, fn_i = evaluate_answer(ans, eval_labels, eval_boxes, target_classes, iou_threshold)
        accumulate(global_tp, global_fp, global_fn, tp_i, fp_i, fn_i)
        accumulate(modal_tp[display_modal], modal_fp[display_modal],
                   modal_fn[display_modal], tp_i, fp_i, fn_i)

    res = {}
    for m in ["TEXT-OPT", "TEXT-SAR"]:
        res[m] = calc_metrics(modal_tp[m], modal_fp[m], modal_fn[m])
    res["Overall"] = calc_metrics(global_tp, global_fp, global_fn)
    return res


# ===================== 表格打印 =====================
VIS_KEYS = ["In-domain", "Cross-domain", "OPT-OPT", "OPT-SAR", "SAR-OPT", "SAR-SAR", "Overall"]
TEXT_KEYS = ["TEXT-OPT", "TEXT-SAR", "Overall"]

def print_summary_table(all_vis, text_res=None, multi=False, compress_mode="similarity_target_avg"):
    """打印汇总表格，all_vis = [(key, breakdown_dict_or_None, gflops, llm_gflops, avg_ref_tokens), ...]"""
    ref_tag = "Multi Reference" if multi else "Single Reference"

    # ---------- Visual Mode ----------
    print("\n")
    print("=" * 120)
    print(f"  [Visual Mode - {ref_tag}]  Reference Token Compression Ablation  (F1 / Recall / Precision)")
    print("=" * 120)

    col_w = 14
    header = f"{'method':>{10}} {'glb':>{4}} {'spatial':>{8}}"
    for k in VIS_KEYS:
        header += f" | {k:^{col_w}}"
    header += f" | {'GFLOPs':^{col_w}}"
    header += f" | {'LLM GFLOPs':^{col_w}}"
    header += f" | {'AvgSpatial':^{col_w}}"
    print(header)
    print("-" * len(header))

    for key, bd, gflops, llm_gflops, avg_ref_toks in all_vis:
        if isinstance(key, tuple):
            avg_t, sp_t = key
            row = f"{compress_mode:>{10}} {avg_t:>{4}} {sp_t:>{8}}"
        else:
            row = f"{key:>{10}} {'':>{4}} {'':>{8}}"
        for k in VIS_KEYS:
            if bd is not None:
                R, P, F1 = bd[k]
                row += f" | {F1:^{col_w}.3f}"
            else:
                row += f" | {'-':^{col_w}}"
        row += f" | {gflops / 1e9:^{col_w}.2f}" if gflops > 0 else f" | {'-':^{col_w}}"
        row += f" | {llm_gflops / 1e9:^{col_w}.2f}" if llm_gflops > 0 else f" | {'-':^{col_w}}"
        row += f" | {avg_ref_toks:^{col_w}.1f}" if avg_ref_toks > 0 else f" | {'-':^{col_w}}"
        print(row)

    print()
    for key, bd, gflops, llm_gflops, avg_ref_toks in all_vis:
        if bd is None:
            continue
        if isinstance(key, tuple):
            label = f"global={key[0]} spatial={key[1]}"
        else:
            label = f"mode={key}"
        print(f"  {label}:", end="")
        for k in VIS_KEYS:
            R, P, F1 = bd[k]
            print(f"  {k}(R={R:.3f} P={P:.3f} F1={F1:.3f})", end="")
        print()

    # ---------- Text Mode ----------
    if text_res is not None:
        print("\n" + "=" * 120)
        print(f"  [Text Mode - {ref_tag}]  SAR-OPT / SAR-SAR  (independent of compression ratio)")
        print("=" * 120)

        header = f"{'':>{8}}"
        for k in TEXT_KEYS:
            header += f" | {k:^{col_w}}"
        print(header)
        print("-" * len(header))

        row = f"{'':>{8}}"
        for k in TEXT_KEYS:
            R, P, F1 = text_res[k]
            row += f" | {F1:^{col_w}.3f}"
        print(row)

        print()
        print("  Detail:", end="")
        for k in TEXT_KEYS:
            R, P, F1 = text_res[k]
            print(f"  {k}(R={R:.3f} P={P:.3f} F1={F1:.3f})", end="")
        print()

    print("=" * 120)


# ===================== 主流程 =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", action="store_true", help="同时运行 Text 模式推理")
    parser.add_argument("--multi", action="store_true", help="使用全部视觉提示（Multi Reference），默认只用第一个（Single Reference）")
    parser.add_argument("--num_samples", type=int, default=0, help="只推理前 N 个样本，0 表示全部")
    parser.add_argument("--data_file", type=str, default="../datasets/Ground3/Ground3-Bench/Ground3-Bench.json")
    parser.add_argument("--gt_file", type=str, default="../datasets/Ground3/Ground3-Bench/Ground3-Bench-cocogt.json")
    parser.add_argument("--model_ckpt", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="",
                        help="保存日志和 JSON 的目录；默认写入 model_ckpt 的上级目录")
    parser.add_argument("--iou_threshold", type=float, default=0.5)
    parser.add_argument("--prompt_type", type=str, default="bbox", choices=["bbox", "point", "mask", "all"])
    parser.add_argument("--compress_mode", type=str, default="similarity_target_avg", choices=["none", "region", "random", "visionzip", "similarity_reference_avg", "similarity_target_avg"])
    parser.add_argument("--global_token", type=int, default=1, choices=[0, 1], help="是否保留 global token（0=不要，1=保留，默认 1）")
    parser.add_argument("--spatial_tokens", type=int, nargs="+", default=[16], help="消融的 ref_spatial_tokens 值列表（>=总数即全部保留，默认 [0, 16, 64, 256, 1024]）")
    parser.add_argument("--mode", type=str, default="eval", choices=["eval", "flops"],
                        help="eval=只推理出结果, flops=推理同时计算FLOPs（默认 eval）")
    args = parser.parse_args()

    suffix = "multi" if args.multi else "single"
    ref_tag = "Multi Reference" if args.multi else "Single Reference"

    # 加载 GT 类别
    if not os.path.exists(args.gt_file):
        raise FileNotFoundError(f"GT File not found: {args.gt_file}")
    with open(args.gt_file, "r") as f:
        gt_data = json.load(f)
    target_classes = [cat["name"] for cat in gt_data["categories"]]
    print(f"Loaded {len(target_classes)} classes from GT.")

    # 加载数据集
    with open(args.data_file, "r") as f:
        dataset = json.load(f)
    if args.num_samples > 0:
        dataset = dataset[:args.num_samples]
    print(f"Loaded {len(dataset)} samples total.")

    # 设置 log 文件
    save_dir = args.save_dir if args.save_dir else os.path.dirname(args.model_ckpt)
    os.makedirs(save_dir, exist_ok=True)
    sp_str = "-".join(str(s) for s in args.spatial_tokens)
    run_tag = f"{suffix}_{args.compress_mode}_global{args.global_token}_sp{sp_str}"
    log_path = os.path.join(save_dir, f"compress_ablation_{run_tag}.log")
    tee = Tee(log_path)
    sys.stdout = tee

    # 加载模型（只加载一次）
    load_model(args.model_ckpt)

    do_flops = args.mode == "flops"

    # prompt_type == "all" 时拆成三轮分别跑，否则只跑一轮
    prompt_types = ["bbox", "point", "mask"] if args.prompt_type == "all" else [args.prompt_type]

    for pt in prompt_types:
        if len(prompt_types) > 1:
            print(f"\n{'#'*70}")
            print(f"# Prompt Type: {pt}")
            print(f"{'#'*70}")

        # ============================================================
        # 1. Visual 模式：逐个参数组合跑
        # ============================================================
        all_visual_results = []  # [(key, bd, gflops, llm_gflops)]
        if args.compress_mode in ("random", "visionzip", "similarity_reference_avg", "similarity_target_avg"):
            for sp_t in args.spatial_tokens:
                print(f"\n{'='*70}")
                print(f"[{args.compress_mode}] global={args.global_token} spatial={sp_t} [{ref_tag}]")
                print(f"{'='*70}")
                set_compress_params(args.global_token, sp_t, args.compress_mode)

                bd, gflops, llm_gflops, avg_ref_toks = run_visual(dataset, args.multi, pt, target_classes, args.iou_threshold, count_flops=do_flops, compress_mode=args.compress_mode)
                print(f"  => Overall F1={bd['Overall'][2]:.3f}")

                all_visual_results.append(((args.global_token, sp_t), bd, gflops, llm_gflops, avg_ref_toks))
        else:
            print(f"\n{'='*70}")
            print(f"ref_compress_mode = {args.compress_mode} [{ref_tag}]")
            print(f"{'='*70}")
            set_compress_params(1, 9999, args.compress_mode)

            bd, gflops, llm_gflops, avg_ref_toks = run_visual(dataset, args.multi, pt, target_classes, args.iou_threshold, count_flops=do_flops, compress_mode=args.compress_mode)
            print(f"  => Overall F1={bd['Overall'][2]:.3f}")

            all_visual_results.append((args.compress_mode, bd, gflops, llm_gflops, avg_ref_toks))

        # 汇总表格（每种 prompt_type 各出一份）
        print_summary_table(all_visual_results, None, multi=args.multi, compress_mode=args.compress_mode)

        # 保存结果到 JSON
        pt_tag = f"_{pt}" if len(prompt_types) > 1 else ""
        save_path = os.path.join(save_dir, f"compress_ablation_{run_tag}{pt_tag}.json")

        save_data = {"visual": {}}
        for key, bd, gflops, llm_gflops, avg_ref_toks in all_visual_results:
            entry = {"gflops": gflops / 1e9, "llm_gflops": llm_gflops / 1e9, "avg_ref_tokens": avg_ref_toks}
            if bd is not None:
                entry.update({k: list(v) if isinstance(v, tuple) else v for k, v in bd.items()})
            save_data["visual"][str(key)] = entry
        with open(save_path, "w") as f:
            json.dump(save_data, f, indent=2)
        print(f"\nResults saved to: {save_path}")

    # ============================================================
    # 2. Text 模式（可选，需要 --text 显式开启，仅 eval 时有意义）
    # ============================================================
    text_results = None
    if args.text:
        print("\n" + "=" * 70)
        print(f"Running Text Mode (SAR-OPT / SAR-SAR) [{ref_tag}] ...")
        print("=" * 70)
        set_compress_params(1, 9999, args.compress_mode)
        text_results = run_text(dataset, args.multi, target_classes, args.iou_threshold)
        print(f"  Text done. TEXT-OPT F1={text_results['TEXT-OPT'][2]:.3f}, "
              f"TEXT-SAR F1={text_results['TEXT-SAR'][2]:.3f}, "
              f"Overall F1={text_results['Overall'][2]:.3f}")

        # 保存 text 结果
        text_save_path = os.path.join(save_dir, f"compress_ablation_{suffix}_text.json")
        text_save_data = {"text": {k: list(v) if isinstance(v, tuple) else v for k, v in text_results.items()}}
        with open(text_save_path, "w") as f:
            json.dump(text_save_data, f, indent=2)
        print(f"Text results saved to: {text_save_path}")

    print("\nAll Finished!")

    sys.stdout = tee.stdout
    tee.close()
    print(f"Log saved to: {log_path}")
