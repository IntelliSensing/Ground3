"""
按 inference_reference_guided.py 的 multi=False 协议（单类别评测，评测口径的默认/唯一行为，
不是可选项），把 Ground3-Bench.json 每条样本裁剪成只保留第一个类别，并为 text 模式单独
筛出 SAR-OPT/SAR-SAR 子集。产物再经 convert_to_qwen_format.py + prepare_reference.py 处理、
合并 visual+text 后即为 Ground3-Bench-qwen3vl-reference.json。
"""
def to_single_class(item):
    vp = item['visual_prompt']
    gt_labels = vp.get('prompt_class') or ['unknown']
    gt_boxes = item.get('label') or [[]]

    new_item = dict(item)
    new_vp = dict(vp)
    new_vp['prompt_class'] = [gt_labels[0]]
    if vp.get('bbox_prompt'):
        new_vp['bbox_prompt'] = [vp['bbox_prompt'][0]]
    if vp.get('point_prompt'):
        new_vp['point_prompt'] = [vp['point_prompt'][0]]
    if vp.get('mask_prompt'):
        new_vp['mask_prompt'] = [vp['mask_prompt'][0]]
    new_item['visual_prompt'] = new_vp
    new_item['label'] = [gt_boxes[0]] if gt_boxes and len(gt_boxes) > 0 else [[]]
    return new_item


def build_visual_and_text(data):
    """输入原始 Ground3-Bench.json 的样本列表，返回 (visual_raw, text_raw) 两个内存list。"""
    visual_single = [to_single_class(d) for d in data]
    text_subset = [d for d in visual_single if d.get('modal_type') in ('SAR-OPT', 'SAR-SAR')]
    return visual_single, text_subset
