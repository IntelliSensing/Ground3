"""
一次性、可重复运行的总脚本：从原始数据直接生成最终训练/评测产物，全程内存传递，
不落任何中间json文件（唯一必然落盘的是渲染出来的参考图PNG，这个是真实资产，本来就该存着）。

完整流程：

160K（训练数据）:
    Ground3-160K.json (原始)
      -> convert_to_qwen_format(normalize=True)   [内存]
      -> prepare_reference.build_reference_data(mode="random")   [内存，渲染红框图落盘]
      -> to_swift_jsonl
    最终产物: Ground3-160K-qwen3vl-reference.json / -swift.jsonl

Bench（评测数据，按 inference_reference_guided.py 的 multi=False 单类别协议）:
    Ground3-Bench.json (原始)
      -> prepare_bench_data.build_visual_and_text()  [内存，裁剪单类别 + 筛text专用SAR子集]
         -> visual_raw (4000条) / text_raw (2000条，仅SAR-OPT/SAR-SAR)
      -> 各自 convert_to_qwen_format(normalize=True)   [内存]
      -> 各自 prepare_reference.build_reference_data
           visual: mode="visual" prompt_type="bbox"
           text:   mode="text"
      -> 合并 visual(4000) + text(2000) = 6000条   [内存]
      -> to_swift_jsonl
    最终产物: Ground3-Bench-qwen3vl-reference.json / -swift.jsonl

用法: python3 prepare_for_swift.py [--160k] [--bench]   # 不带参数则两个都跑
"""
import argparse
import json
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from prepare_reference import DATA_ROOT  # noqa: E402

GROUND3_DIR = Path(DATA_ROOT) / 'Ground3'
K160_DIR = GROUND3_DIR / 'Ground3-160K'
BENCH_DIR = GROUND3_DIR / 'Ground3-Bench'

from convert_to_qwen_format import convert_to_qwen_format  # noqa: E402
from prepare_reference import build_reference_data  # noqa: E402
from prepare_bench_data import build_visual_and_text  # noqa: E402


def write_swift_jsonl(data, dst):
    n = 0
    with open(dst, 'w') as out:
        for d in data:
            images = d['image'] if isinstance(d['image'], list) else [d['image']]
            messages = [{'role': 'user' if t['from'] == 'human' else 'assistant', 'content': t['value']}
                        for t in d['conversations']]
            out.write(json.dumps({'messages': messages, 'images': images}, ensure_ascii=False) + '\n')
            n += 1
    print(f'  swift jsonl: {n} rows -> {dst}')


def build_160k():
    print('=== 160K ===')
    raw_path = K160_DIR / 'Ground3-160K.json'
    reference_path = K160_DIR / 'Ground3-160K-qwen3vl-reference.json'
    swift_path = K160_DIR / 'Ground3-160K-qwen3vl-reference-swift.jsonl'

    with open(raw_path) as f:
        raw = json.load(f)

    print('[1/3] convert_to_qwen_format')
    qwen3vl = [convert_to_qwen_format(s, True) for s in raw]

    print('[2/3] prepare_reference (mode=random, 2:2:1 visual:text:both)')
    reference = build_reference_data(qwen3vl, dataset_name='Ground3-160K', mode='random')

    print('[3/3] 写最终产物')
    with open(reference_path, 'w') as f:
        json.dump(reference, f, ensure_ascii=False)
    print(f'  reference: {len(reference)} rows -> {reference_path}')
    write_swift_jsonl(reference, swift_path)


def build_bench():
    print('=== Bench ===')
    raw_path = BENCH_DIR / 'Ground3-Bench.json'
    reference_path = BENCH_DIR / 'Ground3-Bench-qwen3vl-reference.json'
    swift_path = BENCH_DIR / 'Ground3-Bench-qwen3vl-reference-swift.jsonl'

    with open(raw_path) as f:
        raw = json.load(f)

    print('[1/4] prepare_bench_data（单类别裁剪 + text专用SAR-OPT/SAR-SAR子集）')
    visual_raw, text_raw = build_visual_and_text(raw)
    print(f'  visual: {len(visual_raw)}  text: {len(text_raw)}')

    print('[2/4] convert_to_qwen_format (visual + text)')
    visual_qwen3vl = [convert_to_qwen_format(s, True) for s in visual_raw]
    text_qwen3vl = [convert_to_qwen_format(s, True) for s in text_raw]

    print('[3/4] prepare_reference (visual: mode=visual 强制bbox；text: mode=text)')
    visual_reference = build_reference_data(visual_qwen3vl, dataset_name='Ground3-Bench-visual',
                                             mode='visual', prompt_type='bbox')
    text_reference = build_reference_data(text_qwen3vl, dataset_name='Ground3-Bench-text', mode='text')

    print('[4/4] 合并 visual + text，写最终产物')
    combined = visual_reference + text_reference
    with open(reference_path, 'w') as f:
        json.dump(combined, f, ensure_ascii=False)
    print(f'  reference: {len(visual_reference)} visual + {len(text_reference)} text = {len(combined)} '
          f'-> {reference_path}')
    write_swift_jsonl(combined, swift_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--160k', dest='k160', action='store_true')
    parser.add_argument('--bench', action='store_true')
    args = parser.parse_args()

    run_160k = args.k160 or not (args.k160 or args.bench)
    run_bench = args.bench or not (args.k160 or args.bench)

    if run_160k:
        build_160k()
    if run_bench:
        build_bench()
