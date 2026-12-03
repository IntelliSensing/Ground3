# Tools

Data preparation utilities. All scripts default to the data root `../datasets` next to this repository (the path used by `scripts/`); see each script's `--help` for options.

## Download Ground3 data

| Script | Purpose |
|---|---|
| `download_from_hf.py` | Download Ground3-Train (Ground3-160K + OPT–SAR pair manifest) and Ground3-Bench from HuggingFace, extract the image zips, and rewrite image paths in the JSON files to your local data root. Resumable. |
| `download_from_ms.py` | Same as above, from ModelScope. |

```shell
python tools/download_from_hf.py            # everything (train + bench)
python tools/download_from_hf.py bench      # only Ground3-Bench
python tools/download_from_ms.py train --root /path/to/datasets
```

Resulting layout:

```
datasets/
├── DIOR/ DOTA/ LEVIR/ NWPU-VHR-10/ SARDet_100K/ SODA_A/   # images
├── optsar/                                                # OPT–SAR images (download yourself, see below)
└── Ground3/
    ├── Ground3-160K/Ground3-160K.json, Ground3-160K-cocogt.json
    ├── Ground3-Bench/Ground3-Bench.json, Ground3-Bench-cocogt.json
    └── OPT-SAR-pairs/OPT-SAR-pairs.json
```

## OPT–SAR pairs for Stage 2

| Script | Purpose |
|---|---|
| `build_opt_sar_pairs.py` | Build `OPT-SAR-pairs.json` (64,301 paired optical/SAR images) from the four public datasets M4-SAR, OpenEarthMap-SAR, SpaceNet6 and SpaceNet9. SpaceNet9 provides whole scenes, so the script also cuts them into aligned 1024×1024 OPT/SAR patches using the official tie points. |

The OPT–SAR images are not re-distributed. Download the original datasets into `datasets/optsar/{M4-SAR,OpenEarthMap-SAR,SpaceNet6,SpaceNet9}`, then run the script once. It generates the SpaceNet9 patches and writes the manifest to `datasets/Ground3/OPT-SAR-pairs/OPT-SAR-pairs.json` (the released manifest lists the same pairs, so you can compare against it):

```shell
python tools/build_opt_sar_pairs.py
```

## Training data for MLLM baselines (`mllm_baselines/`)

Only needed to fine-tune general MLLMs (e.g. Qwen2.5-VL / Qwen3-VL with [ms-swift](https://github.com/modelscope/ms-swift)) on Ground3-160K for comparison. Ground3 itself trains directly on `Ground3-160K.json`.

| Script | Purpose |
|---|---|
| `convert_to_qwen_format.py` | Convert Ground3 annotations to the Qwen grounding conversation format (target image + reference image, answer as a JSON list of `bbox2d` + `label`). Writes a Qwen2.5-VL version (pixel boxes) and a Qwen3-VL version (boxes normalized to 0–999). |
| `prepare_reference.py` | Render the visual reference (bbox / point / mask in red) onto the reference image and build the final conversations with visual, text, or both reference modes. |
| `prepare_bench_data.py` | Reduce Ground3-Bench to the single-reference protocol (first category only) and split out the text-reference subset (the SAR→OPT and SAR→SAR entries). |
| `prepare_for_swift.py` | One-shot pipeline that chains the three scripts above and writes ms-swift `jsonl` files for Ground3-160K (training) and Ground3-Bench (6,000 evaluation samples). |

```shell
python tools/mllm_baselines/prepare_for_swift.py            # both
python tools/mllm_baselines/prepare_for_swift.py --bench    # only the benchmark
```
