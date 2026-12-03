#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
from pathlib import Path

# Data root: ../datasets next to the repository (override with GROUND3_DATA_ROOT).
DATA_ROOT = os.environ.get(
    "GROUND3_DATA_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "datasets")))

def convert_to_qwen_format(original_json, NORMALIZE):
    """
    将原始检测数据集格式转换为 Qwen3-VL 的 Grounding 输出格式。
    明确区分：第一张图 (file_name) 是目标检测图，第二张图 (visual_prompt.image_path) 是视觉提示图。
    并将第一张图（目标图）中的 bbox 坐标归一化到 0-999 范围。
    直接使用原始路径，不使用 data_path。
    用户提问使用指定的英文句子，并将 <image> 占位符放在最前面。
    """
    # 提取必要字段
    file_name = original_json["file_name"]          # 第一张图：目标检测图
    visual_prompt = original_json["visual_prompt"]
    prompt_classes = visual_prompt["prompt_class"]  # 类别列表
    label = original_json["label"]                  # 最终答案：第一张图中的所有bbox

    # 获取第一张图（目标图）的宽度和高度
    img_width = original_json["width"]
    img_height = original_json["height"]

    # 构建 image 列表: [第一张图, 第二张图]
    image_list = [
        file_name,                     # 第一张图：目标检测图
        visual_prompt["image_path"],  # 第二张图：视觉提示图
    ]

    # 构建用户提问 (将 <image> 放在最前面，和 Ground3 (prepare_reference.py) 保持一致)
    user_question = (
        "<image>\n"  # 这是第一张图 (目标检测图)
        "<image>\n"  # 这是第二张图 (视觉提示图)
        "Locate all instances of the target category in the image using the provided reference: "
        "The target category is highlighted by a red visual prompt in the second image."
    )

    # 构建 response (将 label 和 prompt_class 一一对应，并将 bbox 归一化到 0-999)
    grounding_results = []
    for i, class_name in enumerate(prompt_classes):
        if i < len(label):  # 确保索引不越界
            bboxes = label[i]
            for bbox in bboxes:
                x1, y1, x2, y2 = bbox
                # 归一化到 0-999 范围
                if NORMALIZE:
                    norm_x1 = int(x1 / img_width * 999)
                    norm_y1 = int(y1 / img_height * 999)
                    norm_x2 = int(x2 / img_width * 999)
                    norm_y2 = int(y2 / img_height * 999)
                else:
                    norm_x1 = int(x1)
                    norm_y1 = int(y1)
                    norm_x2 = int(x2)
                    norm_y2 = int(y2)
                # 创建结构化字典
                grounding_results.append({
                    "bbox2d": [norm_x1, norm_y1, norm_x2, norm_y2],
                    "label": class_name
                })

    # 将结果转换为 JSON 字符串
    response = json.dumps(grounding_results, ensure_ascii=False)

    # 构建 Qwen-VL 格式的样本
    qwen_sample = {
        "image": image_list,  # 这里是一个列表，[第一张图, 第二张图]
        "visual_prompt": {
            "width": visual_prompt["width"],
            "height": visual_prompt["height"],
            "bbox_prompt": visual_prompt.get("bbox_prompt", []),
            "point_prompt": visual_prompt.get("point_prompt", None),
            "mask_prompt": visual_prompt.get("mask_prompt", None),
            "prompt_class": visual_prompt["prompt_class"]
        },
        "conversations": [
            {
                "from": "human",
                "value": user_question
            },
            {
                "from": "gpt",
                "value": response
            }
        ],
    }

    return qwen_sample

if __name__ == "__main__":
    # ========== 配置部分 ==========
    K160 = os.path.join(DATA_ROOT, "Ground3", "Ground3-160K")
    INPUT_FILE = os.path.join(K160, "Ground3-160K.json")
    OUTPUTS = [
        (os.path.join(K160, "Ground3-160K-qwen2.5vl.json"), False),  # Qwen2.5-VL: absolute pixel boxes
        (os.path.join(K160, "Ground3-160K-qwen3vl.json"), True),     # Qwen3-VL: boxes normalized to 0-999
    ]
    # ========== 主程序 ==========
    print(f"正在读取输入文件: {INPUT_FILE}")
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        original_data = json.load(f)  # 这是一个列表

    for OUTPUT_FILE, NORMALIZE in OUTPUTS:
        print(f"正在转换数据格式 (NORMALIZE={NORMALIZE})...")
        converted_data = []

        # 遍历列表中的每一个样本
        for sample in original_data:
            try:
                converted_sample = convert_to_qwen_format(sample, NORMALIZE)
                converted_data.append(converted_sample)
            except Exception as e:
                print(f"转换样本时出错: {sample.get('file_name', 'Unknown')} - {e}")

        print(f"正在写入输出文件: {OUTPUT_FILE}")
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(converted_data, f, ensure_ascii=False)

        print(f"✅ 转换完成：{len(converted_data)} 条 -> {OUTPUT_FILE}")