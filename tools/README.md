# Tools

Data preparation utilities. All scripts default to the data root `../datasets` next to this repository (the path used by `scripts/`); see each script's `--help` for options.

## Download Ground3 data

| Script | Purpose |
|---|---|
| `download_from_hf.py` | Download Ground3-Train (Ground3-160K + OPT–SAR pairs) and Ground3-Bench from HuggingFace, extract the image zips, and rewrite image paths in the JSON files to your local data root. Resumable. |
| `download_from_ms.py` | Same as above, from ModelScope. |

```shell
python tools/download_from_hf.py            # everything: 160k + optsar + bench
python tools/download_from_hf.py 160k       # only Ground3-160K (Stage 1 and 3)
python tools/download_from_hf.py optsar     # only the OPT–SAR pairs (Stage 2, ~50 GB)
python tools/download_from_hf.py bench      # only Ground3-Bench
python tools/download_from_ms.py train --root /path/to/datasets   # 160k + optsar from ModelScope
```

Resulting layout:

```
datasets/
├── DIOR/ DOTA/ LEVIR/ NWPU-VHR-10/ SARDet_100K/ SODA_A/   # images
├── optsar/{M4-SAR,OpenEarthMap-SAR,SpaceNet6,SpaceNet9}/   # OPT–SAR pair images
└── Ground3/
    ├── Ground3-160K/Ground3-160K.json, Ground3-160K-cocogt.json
    ├── Ground3-Bench/Ground3-Bench.json, Ground3-Bench-cocogt.json
    └── OPT-SAR-pairs/OPT-SAR-pairs.json
```

## OPT–SAR pairs for Stage 2

| Script | Purpose |
|---|---|
| `build_opt_sar_pairs.py` | How `OPT-SAR-pairs.json` (64,301 paired optical/SAR images) was built from the four public datasets M4-SAR, OpenEarthMap-SAR, SpaceNet6 and SpaceNet9. SpaceNet9 provides whole scenes, so the script also cuts them into aligned 1024×1024 OPT/SAR patches using the official tie points. |

You do **not** need this script to train Ground3: the download scripts above already provide the manifest and the used images (only those, not the complete original datasets). It is included to document the construction and to rebuild the pairs from the original datasets, downloaded into `datasets/optsar/{M4-SAR,OpenEarthMap-SAR,SpaceNet6,SpaceNet9}`:

```shell
python tools/build_opt_sar_pairs.py
```

## Data for the baseline MLLMs (`baseline_data_prepare/`)

These scripts are **not needed to train or evaluate Ground3**. They prepare Ground3-160K and Ground3-Bench for fine-tuning and evaluating the general MLLMs we compare against (e.g. Qwen2.5-VL / Qwen3-VL), which only accept chat-style data: images + a question + an answer. The visual reference is drawn as a red box (or point / mask) on the reference image instead of being given as coordinates.

| Script | Purpose |
|---|---|
| `convert_to_qwen_format.py` | Turn each Ground3 annotation into a conversation: "locate all instances of the category marked in the second image", answered with a JSON list of `bbox2d` + `label`. Writes a Qwen2.5-VL version (pixel boxes) and a Qwen3-VL version (boxes normalized to 0–999). |
| `prepare_reference.py` | Draw the visual reference onto the reference image and save it; for text references, replace the reference image with the category name. |
| `prepare_bench_data.py` | Apply the same evaluation protocol as `scripts/eval_bench.sh` to the benchmark: keep only the first category of each entry, and take the 2,000 SAR→OPT / SAR→SAR entries as text-reference questions (4,000 visual + 2,000 text = 6,000). |
| `prepare_for_swift.py` | Entry point that runs the three scripts above for Ground3-160K and Ground3-Bench. |

```shell
python tools/baseline_data_prepare/prepare_for_swift.py            # training and benchmark data
python tools/baseline_data_prepare/prepare_for_swift.py --bench    # only the benchmark
```

Outputs (next to the source JSON files):

- `*-qwen3vl-reference.json`: generic ShareGPT/LLaVA-style conversations (`image` + `conversations`), usable by e.g. LLaMA-Factory or the official Qwen fine-tuning code.
- `*-qwen3vl-reference-swift.jsonl`: the same data with the field names of [ms-swift](https://github.com/modelscope/ms-swift) (`messages` + `images`).
