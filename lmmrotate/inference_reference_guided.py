import os
import json
import time
import argparse
import torch
import numpy as np

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.manual_seed(42)
from pathlib import Path
from rapidfuzz import process
from collections import defaultdict
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as maskUtils
from lmmrotate.models import get_inferencer

# model 和 device 保留为全局运行时状态
model = None
device = "cuda" if torch.cuda.is_available() else "cpu"

# ===================== 工具函数 =====================

def build_reference_text(mode, category_str=None):
    """根据模式构建 text_input"""
    if mode == "visual":
        return "The target category is highlighted by a red visual prompt in the second image."
    elif mode == "text":
        return f"The prompted category is {category_str}."
    elif mode == "both":
        return (f"The target category is highlighted by a red visual prompt in the second image, and the prompted category is {category_str}.")
    else:
        raise ValueError(f"Unknown REFERENCE_GUIDED_MODE: {mode}")

def join_categories(cats):
    if not cats:
        return "unknown object"
    if len(cats) == 1:
        return cats[0]
    elif len(cats) == 2:
        return f"{cats[0]} and {cats[1]}"
    else:
        return ", ".join(cats[:-1]) + f", and {cats[-1]}"


def modality_of_path(path):
    """Return ModalityFFN route id: 0=OPT, 1=SAR."""
    return 1 if path and "SARDet" in path else 0


def render_visual_prompt(img_A_path, bbox_prompt=None, point_prompt=None, mask_prompt=None,
                         visual_prompt_type=None, prompt_assign=None):
    img = Image.open(img_A_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    def add_mask(current_overlay, mask):
        if mask is None:
            return current_overlay
        if isinstance(mask.get("counts"), list):
            mask["counts"] = mask["counts"][0]
        decoded = maskUtils.decode(mask).astype(bool)
        mask_rgba = np.zeros((decoded.shape[0], decoded.shape[1], 4), dtype=np.uint8)
        mask_rgba[..., 0] = 255
        mask_rgba[..., 3] = decoded * 128
        return Image.alpha_composite(
            current_overlay, Image.fromarray(mask_rgba, mode="RGBA")
        )

    if prompt_assign:
        assignments = [value.strip() for value in prompt_assign.split(",")]
        num_prompts = max(
            len(bbox_prompt) if bbox_prompt else 0,
            len(point_prompt) if point_prompt else 0,
            len(mask_prompt) if mask_prompt else 0,
        )
        if len(assignments) != num_prompts:
            raise ValueError(
                f"--prompt_assign expects {num_prompts} entries, got {len(assignments)}"
            )
        for idx, prompt_type in enumerate(assignments):
            if prompt_type == "bbox" and bbox_prompt and idx < len(bbox_prompt):
                draw.rectangle(bbox_prompt[idx], outline=(255, 0, 0, 255), width=3)
            elif prompt_type == "point" and point_prompt and idx < len(point_prompt):
                cx, cy = point_prompt[idx]
                draw.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=(255, 0, 0, 204))
            elif prompt_type == "mask" and mask_prompt and idx < len(mask_prompt):
                overlay = add_mask(overlay, mask_prompt[idx])
                draw = ImageDraw.Draw(overlay, "RGBA")
            else:
                raise ValueError(f"Invalid or unavailable prompt assignment: {prompt_type}@{idx}")
    else:
        if visual_prompt_type in ("mask", "all") and mask_prompt:
            for mk in mask_prompt:
                overlay = add_mask(overlay, mk)
                draw = ImageDraw.Draw(overlay, "RGBA")

        if visual_prompt_type in ("bbox", "all") and bbox_prompt:
            for x1, y1, x2, y2 in bbox_prompt:
                draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0, 255), width=3)

        if visual_prompt_type in ("point", "all") and point_prompt:
            for cx, cy in point_prompt:
                draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(255, 0, 0, 204))

    img = Image.alpha_composite(img, overlay)
    return img.convert("RGB")

def crop_reference_image(img_path, bbox_list, expand_ratio=1.2):
    """根据 bbox 列表的并集区域裁剪参考图片，并按 expand_ratio 扩大范围。"""
    img = Image.open(img_path).convert("RGB")
    w, h = img.size

    # 计算所有 bbox 的并集
    x1 = min(b[0] for b in bbox_list)
    y1 = min(b[1] for b in bbox_list)
    x2 = max(b[2] for b in bbox_list)
    y2 = max(b[3] for b in bbox_list)

    # 扩大 expand_ratio
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    new_bw, new_bh = bw * expand_ratio, bh * expand_ratio

    crop_x1 = max(0, int(cx - new_bw / 2))
    crop_y1 = max(0, int(cy - new_bh / 2))
    crop_x2 = min(w, int(cx + new_bw / 2))
    crop_y2 = min(h, int(cy + new_bh / 2))

    return img.crop((crop_x1, crop_y1, crop_x2, crop_y2))

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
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
    for pred_idx, (pcls, pb) in enumerate(all_preds):
        for gt_idx, (gcls, gb) in enumerate(all_gts):
            if pcls == gcls:
                val = iou(pb, gb)
                if val >= iou_thresh:
                    match_candidates.append((val, pred_idx, gt_idx, pcls, gcls))

    match_candidates.sort(reverse=True, key=lambda x: x[0])

    matched_gt = set()
    matched_pred = set()
    match_dict = {}

    for iou_val, pred_idx, gt_idx, pcls, gcls in match_candidates:
        if pred_idx not in matched_pred and gt_idx not in matched_gt:
            matched_pred.add(pred_idx)
            matched_gt.add(gt_idx)
            match_dict[pred_idx] = (gt_idx, iou_val, gcls)

    match_results = []
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    for pred_idx, (pcls, pb) in enumerate(all_preds):
        if pred_idx in match_dict:
            gt_idx, best_iou, best_gt_cls = match_dict[pred_idx]
            tp[pcls] += 1
            is_tp, is_fp = True, False
        else:
            best_iou, best_gt_cls = 0, None
            for gt_idx, (gcls, gb) in enumerate(all_gts):
                val = iou(pb, gb)
                if val > best_iou:
                    best_iou, best_gt_cls = val, gcls
            fp[pcls] += 1
            is_tp, is_fp = False, True

        match_results.append({
            'pred_cls': pcls,
            'pred_box': pb,
            'best_iou': best_iou,
            'matched_gt_idx': match_dict[pred_idx][0] if pred_idx in match_dict else None,
            'matched_gt_cls': best_gt_cls,
            'is_tp': is_tp,
            'is_fp': is_fp
        })

    for idx, (gcls, _) in enumerate(all_gts):
        if idx not in matched_gt:
            fn[gcls] += 1

    return match_results, tp, fp, fn

def draw_bbox_on_image(image, bbox, label, color, font, width=4, show_label=True):
    if bbox is None or len(bbox) < 4:
        return
    bbox_xyxy = [int(round(x)) for x in bbox[:4]]
    draw = ImageDraw.Draw(image)
    draw.rectangle(bbox_xyxy, outline=color, width=width)
    if show_label and label:
        draw.text((bbox_xyxy[0], bbox_xyxy[1] - 25), label, fill=color, font=font)

def visualize_prediction(rendered_ref_image, main_image, gt_dict, match_results,
                         pred_info_list, save_path, mode, show_gt=True, show_match=False):
    img_main_vis = main_image.copy()

    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()

    # GT boxes: green, 细线
    if show_gt and gt_dict:
        for cls, boxes in gt_dict.items():
            for box in boxes:
                draw_bbox_on_image(img_main_vis, box, f"GT:{cls}", "lime", font, width=2)

    if show_match and match_results:
        # 匹配模式：TP 金色粗线，FP 青色细线
        match_dict = {}
        for match in match_results:
            pb = match['pred_box']
            box_key = tuple(int(round(x)) for x in pb)
            match_dict[box_key] = match

        # 先画 TP
        if pred_info_list:
            for pred_info in pred_info_list:
                pb = pred_info['box']
                box_key = tuple(int(round(x)) for x in pb)
                match = match_dict.get(box_key)
                if match and match['is_tp']:
                    draw_bbox_on_image(img_main_vis, pb, None, (255, 255, 0), font, width=4, show_label=False)
            # 再画 FP（覆盖在上面）
            for pred_info in pred_info_list:
                pb = pred_info['box']
                box_key = tuple(int(round(x)) for x in pb)
                match = match_dict.get(box_key)
                if not match or not match['is_tp']:
                    draw_bbox_on_image(img_main_vis, pb, None, (0, 255, 255), font, width=2, show_label=False)
    else:
        # 默认模式：全部金色，标出预测类别（便于区分类别混淆 vs 纯误检）
        if pred_info_list:
            for pred_info in pred_info_list:
                pb = pred_info['box']
                pred_cls = pred_info.get('matched_cls')
                label = f"P:{pred_cls}" if pred_cls else None
                draw_bbox_on_image(img_main_vis, pb, label, "gold", font, width=3, show_label=label is not None)

    if mode == "text":
        img_main_vis.save(save_path)
        return

    img_ref_vis = rendered_ref_image.copy()

    ref_h, ref_w = img_ref_vis.size[1], img_ref_vis.size[0]
    main_h, main_w = img_main_vis.size[1], img_main_vis.size[0]
    target_height = max(ref_h, main_h)

    if ref_h != target_height:
        scale = target_height / ref_h
        img_ref_vis = img_ref_vis.resize((int(ref_w * scale), target_height), Image.Resampling.LANCZOS)
    if main_h != target_height:
        scale = target_height / main_h
        img_main_vis = img_main_vis.resize((int(main_w * scale), target_height), Image.Resampling.LANCZOS)

    combined = Image.new("RGB", (img_ref_vis.size[0] + img_main_vis.size[0], target_height))
    combined.paste(img_ref_vis, (0, 0))
    combined.paste(img_main_vis, (img_ref_vis.size[0], 0))
    combined.save(save_path)

def load_model_if_needed(model_ckpt_path):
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
        model.unwrapped_model.ref_compress_mode = "none"
        print(f"Model loaded on {device}")
    return model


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
        return 0, 0, 0
    return np.mean(all_R), np.mean(all_P), np.mean(all_F1)

def merge_dicts(*dicts):
    merged = defaultdict(int)
    for d in dicts:
        for k, v in d.items():
            merged[k] += v
    return merged

# ===================== 主推理逻辑 =====================
def run_inference(dataset, mode, save_dir, multi, data_file, model_ckpt_path,
                  target_classes, iou_threshold, prompt_type, visualize, calculate_metrics,
                  crop_ref=False, crop_expand_ratio=1.2,
                  filter_modal_types=None, modal_name_mapping=None, pair_name_mapping=None,
                  num_shards=1, shard_id=0, use_modality=False,
                  prompt_assign=None, no_fuzzy_match=True):
    """
    通用推理函数，multi=False 只取第一个参考提示/标签，multi=True 使用全部。
    """
    os.makedirs(save_dir, exist_ok=True)
    dataset_name = Path(data_file).stem

    # 筛选数据集
    if filter_modal_types:
        filtered_data = [(idx, item) for idx, item in enumerate(dataset)
                         if item.get("modal_type") in filter_modal_types]
        print(f"\n=== Processing: {dataset_name} (Filtered: {filter_modal_types}) ===")
        print(f"Filtered {len(filtered_data)} samples from {len(dataset)} total.")
    else:
        filtered_data = list(enumerate(dataset))
        print(f"\n=== Processing: {dataset_name} ===")

    # 数据分片：保留 orig_idx 全局唯一（cache_key 不冲突），按 stride 切分给各 GPU 进程
    if num_shards > 1:
        filtered_data = filtered_data[shard_id::num_shards]
        print(f"Shard {shard_id}/{num_shards}: handling {len(filtered_data)} samples.")

    print(f"Mode: {mode}, Prompt Type: {prompt_type}")

    # 缓存文件路径（加 prompt_type 区分不同视觉提示类型）
    pt_suffix = f"_{prompt_type}" if mode in ("visual", "both") else ""
    if prompt_assign and mode in ("visual", "both"):
        pt_suffix += "_assign-" + prompt_assign.replace(",", "-")
    cache_file = os.path.join(save_dir, f"{dataset_name}_{mode}{pt_suffix}_results.json")

    # 加载缓存
    cached_results = {}
    if os.path.exists(cache_file):
        print(f"Found cache file: {cache_file}")
        try:
            with open(cache_file, "r") as f:
                cached_results = json.load(f)
            print(f"Loaded {len(cached_results)} cached results.")
        except Exception as e:
            print(f"Failed to load cache: {e}. Will re-infer.")
            cached_results = {}

    # 初始化指标
    if calculate_metrics:
        log_path = os.path.join(save_dir, f"{dataset_name}_{mode}{pt_suffix}.log")
        global_tp = defaultdict(int)
        global_fp = defaultdict(int)
        global_fn = defaultdict(int)
        modal_tp = defaultdict(lambda: defaultdict(int))
        modal_fp = defaultdict(lambda: defaultdict(int))
        modal_fn = defaultdict(lambda: defaultdict(int))
        pair_tp = defaultdict(lambda: defaultdict(int))
        pair_fp = defaultdict(lambda: defaultdict(int))
        pair_fn = defaultdict(lambda: defaultdict(int))
        log = open(log_path, "w")
        log.write(f"=== Dataset: {dataset_name} ===\nMode: {mode}\n")
    else:
        log = None

    inference_results = {}
    elapsed_times = []
    error_samples = []  # 记录被静默吞掉异常的样本 orig_idx

    # 遍历数据
    for orig_idx, item in tqdm(filtered_data, desc=f"Inference ({mode})"):
        main_image = item["file_name"]
        ref_image = item["visual_prompt"]["image_path"]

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

        # 应用名称映射
        display_modal = modal_name_mapping.get(modal_type, modal_type) if modal_name_mapping else modal_type
        display_pair = pair_name_mapping.get(pair_type, pair_type) if pair_name_mapping else pair_type

        if not os.path.exists(main_image):
            continue
        if mode in ("visual", "both") and not os.path.exists(ref_image):
            continue

        cache_key = str(orig_idx)
        ans = None
        elapsed = 0

        # 1. 尝试从缓存读取
        if cache_key in cached_results:
            cached_item = cached_results[cache_key]
            if cached_item is not None:
                ans = {
                    "bboxes": cached_item["bboxes"],
                    "labels": cached_item["labels"]
                }
                elapsed = cached_item.get("elapsed", 0)

        # 2. 如果没有缓存，进行推理
        if ans is None:
            mdl = load_model_if_needed(model_ckpt_path)

            img_main = Image.open(main_image).convert("RGB")
            category_str = join_categories(eval_labels)
            text_input = build_reference_text(mode, category_str)

            # 构建图像输入
            if mode in ("visual", "both"):
                if crop_ref and ref_box:
                    img_ref = crop_reference_image(ref_image, ref_box, expand_ratio=crop_expand_ratio)
                else:
                    img_ref = render_visual_prompt(
                        ref_image,
                        bbox_prompt=ref_box,
                        point_prompt=ref_point,
                        mask_prompt=ref_mask,
                        visual_prompt_type=prompt_type,
                        prompt_assign=prompt_assign,
                    )
                images = [img_main, img_ref]
                if use_modality:
                    modality = [modality_of_path(main_image), modality_of_path(ref_image)]
                else:
                    modality = None
            else:
                images = [img_main]
                if use_modality:
                    modality = [modality_of_path(main_image)]
                else:
                    modality = None

            start = time.time()
            try:
                answer = mdl(images, text_input=text_input, target_image_index=0, modality=modality)
                ans_raw = answer.get("<REFERENCE_GUIDED_TO_OD>")
                if ans_raw:
                    ans = {"bboxes": ans_raw["bboxes"], "labels": ans_raw["labels"]}
                else:
                    ans = {"bboxes": [], "labels": []}
            except Exception as e:
                print(f"Error inferring sample {orig_idx}: {e}")
                error_samples.append(orig_idx)
                ans = None  # 失败样本不缓存、不计指标 -> 下次跑只补这些
            elapsed = time.time() - start
            elapsed_times.append(elapsed)

            # 只缓存成功的样本；失败的不写入 -> 视作未完成，后续重跑时只补它们
            if ans is not None:
                inference_results[cache_key] = {
                    "bboxes": ans["bboxes"],
                    "labels": ans["labels"],
                    "elapsed": elapsed
                }

        # 3. 后处理与指标计算
        need_process = visualize or calculate_metrics
        if need_process and ans:
            gt_dict_img = defaultdict(list)
            for cname, boxes in zip(eval_labels, eval_boxes):
                gt_dict_img[cname].extend(boxes)

            pred_dict_img = defaultdict(list)
            pred_info_list = [] if visualize else None

            for box, cls in zip(ans["bboxes"], ans["labels"]):
                cls_lower = cls.lower()
                best_match = cls_lower if no_fuzzy_match else process.extractOne(cls_lower, target_classes)[0]
                box_norm = safe_rectangle(box)

                if box_norm is not None:
                    pred_dict_img[best_match].append(box_norm)
                    if visualize:
                        pred_info_list.append({
                            'box': box_norm,
                            'matched_cls': best_match
                        })

            match_results, tp_i, fp_i, fn_i = match_predictions_to_groundtruth(
                gt_dict_img, pred_dict_img, iou_threshold
            )

            # 累计指标
            if calculate_metrics:
                all_classes = set(list(tp_i.keys()) + list(fp_i.keys()) + list(fn_i.keys()))
                for c in all_classes:
                    global_tp[c] += tp_i[c]
                    global_fp[c] += fp_i[c]
                    global_fn[c] += fn_i[c]
                    modal_tp[display_modal][c] += tp_i[c]
                    modal_fp[display_modal][c] += fp_i[c]
                    modal_fn[display_modal][c] += fn_i[c]
                    pair_tp[display_pair][c] += tp_i[c]
                    pair_fp[display_pair][c] += fp_i[c]
                    pair_fn[display_pair][c] += fn_i[c]

                gt_count = sum(len(b) for b in eval_boxes) if multi else len(eval_boxes[0]) if eval_boxes and eval_boxes[0] else 0
                log.write(
                    f"[{orig_idx + 1:04d}] {display_modal:10s} {display_pair:20s} "
                    f"GT={gt_count:3d} Pred={len(ans['bboxes']):3d} Time={elapsed:.2f}s\n"
                )

            # 可视化
            if visualize:
                vis_save_dir = os.path.join(save_dir, "vis", mode)
                os.makedirs(vis_save_dir, exist_ok=True)
                save_path = os.path.join(vis_save_dir, f"{orig_idx + 1:04d}.jpg")
                img_main_pil = Image.open(main_image).convert("RGB")
                if crop_ref and ref_box:
                    rendered_ref_image = crop_reference_image(
                        ref_image, ref_box, expand_ratio=crop_expand_ratio
                    )
                else:
                    rendered_ref_image = render_visual_prompt(
                        ref_image,
                        bbox_prompt=ref_box,
                        point_prompt=ref_point,
                        mask_prompt=ref_mask,
                        visual_prompt_type=prompt_type,
                        prompt_assign=prompt_assign,
                    )
                visualize_prediction(
                    rendered_ref_image, img_main_pil, gt_dict_img, match_results,
                    pred_info_list, save_path, mode
                )

    # 4. 打印当前 mode 的平均单样本推理耗时
    if elapsed_times:
        avg_time = sum(elapsed_times) / len(elapsed_times)
        print(f"\n[{mode} mode] Inferred {len(elapsed_times)} samples, "
              f"avg {avg_time:.4f}s/sample, total {sum(elapsed_times):.2f}s")

    # 4b. 推理错误汇总：失败样本未被缓存，必须显著打印 + 落盘，方便下次只补这些
    if error_samples:
        fail_file = os.path.join(save_dir, f"{dataset_name}_{mode}{pt_suffix}_failed.json")
        with open(fail_file, "w") as ff:
            json.dump(sorted(error_samples), ff)
        warn = (f"\n{'!'*72}\n"
                f"!! {len(error_samples)} / {len(filtered_data)} samples FAILED inference "
                f"(NOT cached -> will be retried on next run).\n"
                f"!! Failed orig_idx ({len(error_samples)}):\n"
                f"!! {sorted(error_samples)}\n"
                f"!! Recorded to: {fail_file}\n"
                f"!! This run's predict file is INCOMPLETE; metrics not final until "
                f"all samples succeed.\n"
                f"{'!'*72}")
        print(warn)
        if log is not None:
            log.write(warn + "\n")
    else:
        print(f"\n[{mode} mode] All {len(filtered_data)} samples succeeded — predict file complete.")

    # 5. 保存新结果到缓存
    if inference_results:
        merged_results = {**cached_results, **inference_results}
        print(f"\nSaving inference results to {cache_file}")
        with open(cache_file, "w") as f:
            json.dump(merged_results, f, indent=2)

    # 6. 输出统计结果
    if calculate_metrics:
        # 计算各分布的指标
        def _metrics_or_none(tp_d, fp_d, fn_d):
            if not tp_d and not fp_d and not fn_d:
                return None
            return calc_metrics(tp_d, fp_d, fn_d)

        in_domain_pairs = ["DIOR-DIOR", "DOTA-DOTA", "NWPU-NWPU"]
        cross_domain_pairs = ["DIOR-DOTA", "DOTA-DIOR", "NWPU-DOTA", "DOTA-NWPU", "NWPU-DIOR", "DIOR-NWPU"]

        if pair_name_mapping:
            # Text 模式：用映射后的名称
            col_keys = list(dict.fromkeys(modal_name_mapping.values())) + ["Overall"]
            breakdown = {}
            for mk in col_keys[:-1]:
                breakdown[mk] = _metrics_or_none(modal_tp.get(mk, {}), modal_fp.get(mk, {}), modal_fn.get(mk, {}))
            breakdown["Overall"] = _metrics_or_none(global_tp, global_fp, global_fn)
        else:
            # Visual 模式：In-domain / Cross-domain / OPT-OPT / OPT-SAR / SAR-OPT / SAR-SAR / Overall
            col_keys = ["In-domain", "Cross-domain", "OPT-OPT", "OPT-SAR", "SAR-OPT", "SAR-SAR", "Overall"]
            breakdown = {}

            in_tp = merge_dicts(*[pair_tp[p] for p in in_domain_pairs if p in pair_tp])
            in_fp = merge_dicts(*[pair_fp[p] for p in in_domain_pairs if p in pair_fp])
            in_fn = merge_dicts(*[pair_fn[p] for p in in_domain_pairs if p in pair_fn])
            breakdown["In-domain"] = _metrics_or_none(in_tp, in_fp, in_fn)

            cross_tp = merge_dicts(*[pair_tp[p] for p in cross_domain_pairs if p in pair_tp])
            cross_fp = merge_dicts(*[pair_fp[p] for p in cross_domain_pairs if p in pair_fp])
            cross_fn = merge_dicts(*[pair_fn[p] for p in cross_domain_pairs if p in pair_fn])
            breakdown["Cross-domain"] = _metrics_or_none(cross_tp, cross_fp, cross_fn)

            opt_tp = merge_dicts(in_tp, cross_tp)
            opt_fp = merge_dicts(in_fp, cross_fp)
            opt_fn = merge_dicts(in_fn, cross_fn)
            breakdown["OPT-OPT"] = _metrics_or_none(opt_tp, opt_fp, opt_fn)

            for modal in ["OPT-SAR", "SAR-OPT", "SAR-SAR"]:
                breakdown[modal] = _metrics_or_none(modal_tp.get(modal, {}), modal_fp.get(modal, {}), modal_fn.get(modal, {}))

            breakdown["Overall"] = _metrics_or_none(global_tp, global_fp, global_fn)

        # 打印表格
        cw = 16
        header = " " * 10 + "".join(f"| {k:^{cw}}" for k in col_keys)
        sep = "-" * len(header)

        def fmt_metric(m):
            if m is None:
                return f"{'  -':^{cw}}"
            R, P, F1 = m
            return f"{F1:^{cw}.3f}"

        row = f"{'F1':>10}" + "".join(f"| {fmt_metric(breakdown[k])}" for k in col_keys)

        print(f"\n{'='*len(header)}")
        print(f"  {mode} mode ({prompt_type}) - (F1 / Recall / Precision)")
        print(f"{'='*len(header)}")
        print(header)
        print(sep)
        print(row)

        # 详细数值
        print()
        for k in col_keys:
            m = breakdown[k]
            if m is not None:
                R, P, F1 = m
                print(f"  {k}: R={R:.3f}  P={P:.3f}  F1={F1:.3f}")

        # 写 log
        log.write(f"\n{'='*60}\n")
        log.write(header + "\n")
        log.write(sep + "\n")
        log.write(row + "\n\n")
        for k in col_keys:
            m = breakdown[k]
            if m is not None:
                R, P, F1 = m
                log.write(f"  {k}: R={R:.3f}  P={P:.3f}  F1={F1:.3f}\n")

        log.close()
        print(f"\nResults saved to: {log_path}")

# ===================== 主流程入口 =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--multi", action="store_true", help="使用全部视觉提示（Multi Reference），默认只用第一个（Single Reference）")
    parser.add_argument("--num_samples", type=int, default=0, help="只推理前 N 个样本，0 表示全部")
    parser.add_argument("--data_file", type=str, default="../datasets/Ground3/Ground3-Bench/Ground3-Bench.json")
    parser.add_argument("--gt_file", type=str, default="../datasets/Ground3/Ground3-Bench/Ground3-Bench-cocogt.json")
    # parser.add_argument("--data_file", type=str, default="../datasets/NWPU-DOTA/NWPU-DOTA-Bench.json")
    # parser.add_argument("--gt_file", type=str, default="../datasets/NWPU-DOTA/NWPU-DOTA-Bench-cocogt.json")
    parser.add_argument("--model_ckpt", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="", help="保存目录，默认根据 --multi 自动选择")
    parser.add_argument("--iou_threshold", type=float, default=0.5)
    parser.add_argument("--prompt_type", type=str, default="bbox", choices=["bbox", "point", "mask", "all"])
    parser.add_argument(
        "--prompt_assign", type=str, default="",
        help="Assign one prompt type per multi-reference category, e.g. bbox,mask,point",
    )
    parser.add_argument(
        "--fuzzy_match", action="store_true",
        help="用 rapidfuzz 把预测标签模糊映射到最近的官方类别名（默认不启用，直接用模型输出的原始（小写）标签字符串分类统计）",
    )
    parser.add_argument("--visualize", action="store_true", help="保存可视化结果")
    parser.add_argument("--no_metrics", action="store_true", help="不计算指标")
    parser.add_argument("--text", action="store_true", help="同时跑 Text 模式（SAR-OPT/SAR-SAR），默认不跑")
    parser.add_argument("--modality", action="store_true", help="推理时按图片来源传入 ModalityFFN 路由标签（OPT=0, SAR=1）")
    parser.add_argument("--crop_ref", action="store_true", help="裁剪参考图片代替叠红框，按 bbox 区域放大后裁剪")
    parser.add_argument("--crop_expand_ratio", type=float, default=1.2, help="裁剪参考图片时 bbox 扩大比例（默认 1.2）")
    parser.add_argument("--num_shards", type=int, default=1, help="多GPU推理时的总分片数（每个进程一张卡）")
    parser.add_argument("--shard_id", type=int, default=0, help="当前进程的分片编号 [0, num_shards)")
    args = parser.parse_args()

    ref_tag = "Multi Reference" if args.multi else "Single Reference"
    if args.save_dir:
        base_save_dir = args.save_dir
    elif args.multi:
        base_save_dir = "vis_results_multi_view/Ground3-v2/full/debug"
    else:
        base_save_dir = "vis_results_single_view/Ground3-v2/full/lmmrotate-single-reference-guided-0.5"

    visualize = args.visualize
    calculate_metrics = not args.no_metrics

    # 0. 全局初始化：加载类别列表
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

    # prompt_type == "all" 时拆成三轮分别跑，否则只跑一轮
    prompt_types = ["bbox", "point", "mask"] if args.prompt_type == "all" else [args.prompt_type]

    modal_mapping = {
        "SAR-OPT": "TEXT-OPT",
        "SAR-SAR": "TEXT-SAR"
    }
    pair_mapping = {
        "SARDet_100K-DIOR": "TEXT-DIOR",
        "SARDet_100K-DOTA": "TEXT-DOTA",
        "SARDet_100K-SARDet_100K": "TEXT-SAR"
    }

    common_kwargs_base = dict(
        multi=args.multi,
        data_file=args.data_file,
        model_ckpt_path=args.model_ckpt,
        target_classes=target_classes,
        iou_threshold=args.iou_threshold,
        visualize=visualize,
        calculate_metrics=calculate_metrics,
        crop_ref=args.crop_ref,
        crop_expand_ratio=args.crop_expand_ratio,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
        use_modality=args.modality,
        prompt_assign=args.prompt_assign or None,
        no_fuzzy_match=not args.fuzzy_match,
    )

    # Visual 模式：每种 prompt_type 各跑一轮
    for pt in prompt_types:
        print("\n" + "=" * 70)
        print(f"Visual Mode [{pt}]: Processing All Data ({ref_tag})")
        print("=" * 70)

        run_inference(
            dataset=dataset,
            mode="visual",
            save_dir=base_save_dir,
            prompt_type=pt,
            **common_kwargs_base,
        )

    # Text 模式：需要 --text 显式开启，只跑一次（与 prompt_type 无关）
    if args.text:
        print("\n" + "=" * 70)
        print(f"Text Mode: Processing SAR-OPT/SAR-SAR ({ref_tag})")
        print("=" * 70)

        run_inference(
            dataset=dataset,
            mode="text",
            save_dir=base_save_dir,
            prompt_type=args.prompt_type,
            filter_modal_types=["SAR-OPT", "SAR-SAR"],
            modal_name_mapping=modal_mapping,
            pair_name_mapping=pair_mapping,
            **common_kwargs_base,
        )

    print("\n" + "=" * 70)
    print("All Finished!")
    print("=" * 70)
