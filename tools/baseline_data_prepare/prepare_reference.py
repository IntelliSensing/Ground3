"""
prepare_reference.py

为 Grounding 数据集生成带参考提示的 ShareGPT 格式训练数据，
叠加视觉提示图像，支持视觉/文本/混合三种参考模式。

分两阶段执行，避免多进程并发写渲染图时互相覆盖：
  阶段一（单进程）：遍历全部样本，决定每个样本的 mode/prompt_type，并按内容去重
                    分配渲染图的目标路径。纯内存字典操作，没有并发，不可能出错。
  阶段二（多进程）：只对阶段一去重后的"不重复渲染任务"并行渲染保存，各任务目标路径
                    互不相同，worker 之间没有共享状态，天然安全。
  阶段三（单进程）：用阶段一分配好的路径，拼出每条样本最终的 conversations。
"""

import io
import json
import os
import random
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as maskUtils
from tqdm import tqdm

# Data root: ../datasets next to the repository (override with GROUND3_DATA_ROOT).
DATA_ROOT = os.environ.get(
    "GROUND3_DATA_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "datasets")))


# ============================================================
#  工具函数
# ============================================================

def format_category_list(categories):
    """将类别列表拼接为自然语言字符串，如 'cat, dog, and bird'。"""
    if len(categories) == 1:
        return categories[0]
    if len(categories) == 2:
        return f"{categories[0]} and {categories[1]}"
    return ", ".join(categories[:-1]) + f", and {categories[-1]}"


def get_available_prompt_types(visual_prompt):
    """检查 visual_prompt 中可用的提示类型（bbox / point / mask）。"""
    available = []
    if visual_prompt.get("bbox_prompt"):
        available.append("bbox")
    if visual_prompt.get("point_prompt"):
        available.append("point")
    if visual_prompt.get("mask_prompt"):
        available.append("mask")
    return available


def normalize_prompt_key(visual_prompt, prompt_type):
    """将 visual_prompt 中的提示数据标准化，用于去重比较（可哈希）。"""
    result = {}
    if prompt_type in ("bbox", "all") and visual_prompt.get("bbox_prompt"):
        result["bbox"] = tuple(sorted(tuple(map(float, b)) for b in visual_prompt["bbox_prompt"]))
    if prompt_type in ("point", "all") and visual_prompt.get("point_prompt"):
        result["point"] = tuple(sorted(tuple(map(float, p)) for p in visual_prompt["point_prompt"]))
    if prompt_type in ("mask", "all") and visual_prompt.get("mask_prompt"):
        result["mask"] = tuple(sorted(
            ((tuple(m.get("size", [])), m.get("counts", "")) for m in visual_prompt["mask_prompt"]),
            key=lambda x: (x[0], x[1]),
        ))
    return tuple(sorted(result.items()))


def get_save_dir(image_path, prompt_type, dataset_name):
    """渲染图存放目录：<DATA_ROOT>/reference/<dataset_name>/<prompt_type>/<原图相对 DATA_ROOT 的路径>/"""
    image_path = os.path.abspath(image_path)
    if image_path.startswith(DATA_ROOT + os.sep):
        rest = os.path.relpath(image_path, DATA_ROOT)
    else:
        rest = image_path.lstrip(os.sep)
    subdir = os.path.dirname(rest)
    name = os.path.splitext(os.path.basename(rest))[0]
    return os.path.join(DATA_ROOT, "reference", dataset_name, prompt_type, subdir, name)


# ============================================================
#  视觉提示渲染
# ============================================================

def render_visual_prompt(image_path, visual_prompt, prompt_type=None):
    """
    在原图上叠加红色视觉提示（bbox / point / mask），返回渲染后的 PNG bytes。
    画哪些类型看visual_prompt里实际带了哪些key(bbox_prompt/point_prompt/mask_prompt)，
    不看prompt_type参数——同一张参考图允许同时混用多种类型(比如一个类别用mask、另一个
    类别用bbox)，prompt_type参数只是保留兼容旧调用方式，不再用来当"只画这一种"的开关。
    """
    img = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    if visual_prompt.get("mask_prompt"):
        for mk in visual_prompt["mask_prompt"]:
            if mk is None:
                continue
            if isinstance(mk.get("counts"), list):
                mk["counts"] = mk["counts"][0]
            binary_mask = maskUtils.decode(mk).astype(bool)
            rgba = np.zeros((*binary_mask.shape, 4), dtype=np.uint8)
            rgba[..., 0] = 255
            rgba[..., 3] = (binary_mask * 160).astype(np.uint8)
            overlay = Image.alpha_composite(overlay, Image.fromarray(rgba, "RGBA"))

    if visual_prompt.get("bbox_prompt"):
        for x1, y1, x2, y2 in visual_prompt["bbox_prompt"]:
            draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0, 160), width=3)

    if visual_prompt.get("point_prompt"):
        for pt in visual_prompt["point_prompt"]:
            cx, cy = pt[0], pt[1]
            r = pt[2] if len(pt) > 2 else 3  # 半径按mask内切圆比例算好带在点里，没有就退回默认3px
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 0, 0, 160))

    img = Image.alpha_composite(img, overlay).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_job(args):
    """阶段二的worker：渲染一个去重后的任务，保存到阶段一已分配好的路径。"""
    img_path, ref_img, vp, ptype = args
    if os.path.exists(img_path):
        return img_path  # 支持重跑续接：已经渲染过的直接跳过
    os.makedirs(os.path.dirname(img_path), exist_ok=True)
    rendered = render_visual_prompt(ref_img, vp, ptype)
    Image.open(io.BytesIO(rendered)).convert("RGB").save(img_path)
    return img_path


# ============================================================
#  对话 Prompt 构建
# ============================================================

MODE_VISUAL = "visual"
MODE_TEXT = "text"
MODE_BOTH = "both"


def build_conversation_prompt(mode, category_str):
    """根据参考模式构建对话中的 human prompt。"""
    base = "Locate all instances of the target category in the image using the provided reference: "
    if mode == MODE_VISUAL:
        return f"<image>\n<image>\n{base}The target category is highlighted by a red visual prompt in the second image."
    elif mode == MODE_TEXT:
        return f"<image>\n{base}The prompted category is {category_str}."
    else:
        return f"<image>\n<image>\n{base}The target category is highlighted by a red visual prompt in the second image, and the prompted category is {category_str}."


# ============================================================
#  主流程（可作为函数直接导入调用，也可作为命令行脚本独立运行）
# ============================================================

def build_reference_data(data, dataset_name, mode="random", prompt_type="random", num_workers=16, seed=42,
                          show_progress=True):
    """
    输入: convert_to_qwen_format 产出的样本列表（内存中的list，不需要先落盘）。
    输出: 最终 reference 格式的样本列表（内存中的list）。
    副作用: 会往 datasets/reference/<dataset_name>/... 下渲染红框参考图（这部分是真实资产，
            没法只留内存里，本来就该落盘）。
    """
    random.seed(seed)
    mode_choices = [MODE_VISUAL, MODE_TEXT, MODE_BOTH]
    mode_weights = [2, 2, 1]  # visual : text : both = 2 : 2 : 1

    # ---------------- 阶段一：单进程，决定 mode + 去重分配渲染路径 ----------------
    sample_plan = []  # 每个样本: (mode, prompt_type, img_path_or_None)
    render_key_to_path = {}  # (save_dir, content_key) -> img_path，去重用
    unique_jobs = []  # 需要实际渲染的任务列表: (img_path, ref_img, vp, ptype)
    next_idx_per_dir = {}  # save_dir -> 下一个可用编号，单进程下天然无竞态

    for sample in data:
        smode = random.choices(mode_choices, weights=mode_weights, k=1)[0] if mode == "random" else mode
        vp = sample.get("visual_prompt", {})

        if smode == MODE_TEXT:
            sample_plan.append((smode, None, None))
            continue

        if prompt_type == "random":
            available = get_available_prompt_types(vp)
            ptype = random.choice(available) if available else "bbox"
        else:
            ptype = prompt_type
        ref_img = sample["image"][1] if len(sample["image"]) > 1 else sample["image"][0]
        save_dir = get_save_dir(ref_img, ptype, dataset_name)

        dedup_key = (save_dir, normalize_prompt_key(vp, ptype))
        if dedup_key in render_key_to_path:
            img_path = render_key_to_path[dedup_key]
        else:
            n = next_idx_per_dir.get(save_dir, 0)
            next_idx_per_dir[save_dir] = n + 1
            img_path = os.path.join(save_dir, f"vis_{n:04d}.png")
            render_key_to_path[dedup_key] = img_path
            unique_jobs.append((img_path, ref_img, vp, ptype))

        sample_plan.append((smode, ptype, img_path))

    if show_progress:
        print(f"  总样本数: {len(data)}  需渲染(未去重): {sum(1 for m,_,p in sample_plan if p)}  "
              f"去重后实际渲染任务数: {len(unique_jobs)}")

    # ---------------- 阶段二：多进程，只渲染去重后的任务，路径互不相同，天然安全 ----------------
    with Pool(num_workers) as pool:
        jobs_iter = pool.imap_unordered(render_job, unique_jobs)
        if show_progress:
            jobs_iter = tqdm(jobs_iter, total=len(unique_jobs))
        list(jobs_iter)

    # ---------------- 阶段三：单进程，拼出最终样本 ----------------
    output = []
    for sample, (smode, ptype, img_path) in zip(data, sample_plan):
        vp = sample.get("visual_prompt", {})
        categories = vp.get("prompt_class", [])
        category_str = format_category_list(categories) if categories else "the target"

        target_img = sample["image"][0]
        images = [target_img] if smode == MODE_TEXT else [target_img, img_path]

        response = sample["conversations"][1]["value"] if len(sample["conversations"]) > 1 else ""

        output.append({
            "image": images,
            "conversations": [
                {"from": "human", "value": build_conversation_prompt(smode, category_str)},
                {"from": "gpt", "value": response},
            ],
        })

    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=os.path.join(DATA_ROOT, "Ground3", "Ground3-160K", "Ground3-160K-qwen3vl.json"))
    parser.add_argument("--output", default=os.path.join(DATA_ROOT, "Ground3", "Ground3-160K", "Ground3-160K-qwen3vl-reference.json"))
    parser.add_argument("--dataset-name", default="Ground3-160K",
                         help="渲染图存放子目录名，如 Ground3-160K / Ground3-Bench，不同数据集互不干扰")
    parser.add_argument("--mode", choices=["random", MODE_VISUAL, MODE_TEXT, MODE_BOTH], default="random",
                         help="random=按2:2:1随机加权(160K默认)；否则强制对全部样本使用同一种mode(Bench评测用)")
    parser.add_argument("--prompt-type", choices=["random", "bbox", "point", "mask"], default="random",
                         help="random=在该样本可用的类型里随机挑(160K默认)；否则强制全部用同一种视觉提示类型(Bench评测用，保证可复现)")
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.input) as f:
        data = json.load(f)

    print("阶段一：单进程规划渲染任务...")
    output = build_reference_data(data, args.dataset_name, args.mode, args.prompt_type, args.num_workers, args.seed)

    print(f"Done: {len(output)} / {len(data)}")
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"Saved: {args.output}")
