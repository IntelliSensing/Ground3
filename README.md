<div align="center">

<img src="assets/logo.jpg" width="160" alt="Ground3 logo">

<h1>Ground3: Large Multimodal Model for Grounded Detection across Optical, SAR, and Text Modalities</h1>

Ruiqing Yu, Jiancheng Pan, Yanxing Liu, Jiuniu Wang, Wenjia Xu

<!-- TODO: affiliations -->

**AAAI 2027**

<!-- TODO: paper and arXiv links -->
<a href="#"><img src="https://img.shields.io/badge/Paper-AAAI%202027-blue" alt="Paper"></a>
<a href="#"><img src="https://img.shields.io/badge/arXiv-coming%20soon-b31b1b?logo=arxiv" alt="arXiv"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-Apache%202.0-green" alt="Code License"></a>
<br>
<a href="https://huggingface.co/BenQing2002/Ground3"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Model-ffc107" alt="HuggingFace model"></a>
<a href="https://huggingface.co/datasets/BenQing2002/Ground3-Train"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Ground3--Train-ffc107" alt="HuggingFace Ground3-Train"></a>
<a href="https://huggingface.co/datasets/BenQing2002/Ground3-Bench"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Ground3--Bench-ffc107" alt="HuggingFace Ground3-Bench"></a>
<br>
<a href="https://modelscope.cn/models/benqing/Ground3"><img src="https://img.shields.io/badge/ModelScope-Model-624aff" alt="ModelScope model"></a>
<a href="https://modelscope.cn/datasets/benqing/Ground3-160K"><img src="https://img.shields.io/badge/ModelScope-Ground3--Train-624aff" alt="ModelScope Ground3-Train"></a>
<a href="https://modelscope.cn/datasets/benqing/Ground3-Bench"><img src="https://img.shields.io/badge/ModelScope-Ground3--Bench-624aff" alt="ModelScope Ground3-Bench"></a>

</div>

## 📢 News

- **[2026.12.03]** 🔥 The code, model weights, training data (Ground3-160K and the OPT–SAR pair manifest) and Ground3-Bench are released! Weights and data are available on HuggingFace and ModelScope.
- **[2026.12.01]** 🎉 Ground3 has been accepted to **AAAI 2027**!

## 📖 Introduction

<p align="center"><img src="assets/teaser.svg" width="75%"></p>

Ground3 studies **multimodal reference-guided grounding** in remote sensing: given a *reference* and a *target* image, the model localizes **all instances of the referenced category** in the target. The reference can be

- a **visual reference**: an object marked in another image, which may be **optical (OPT)** or **SAR**, or
- a **text reference**: a category name.

This yields six reference–target settings: OPT→OPT, OPT→SAR, SAR→OPT, SAR→SAR, TEXT→OPT and TEXT→SAR.

<p align="center"><img src="assets/overview.jpg" width="100%"></p>
<p align="center"><em>Overview of the task, the datasets (Ground3-Bench and Ground3-160K) and the performance of Ground3.</em></p>

**Highlights**

- **Ground3-Bench**: a manually verified benchmark covering the six reference–target settings. **Ground3-160K**: a large-scale training set with both visual and text references.
- **Three-stage training** on top of Florence-2-large:
  1. **Reference-guided grounding warmup** (SFT) establishes the basic task capability.
  2. **Contrastive Alignment via Modality Experts**: multi-level InfoNCE pulls SAR features toward stop-gradient optical targets on paired OPT–SAR images. OPT/SAR expert FFNs in the vision tower absorb the interference between alignment and grounding.
  3. **Modality-Aware GRPO (MA-GRPO)** optimizes box-level localization directly with a multi-instance soft-F1 reward. The reward uses IoU for OPT targets and DIoU for SAR targets.
- **Reference Token Compression**: a training-free strategy that discards background-dominated reference tokens.

<p align="center"><img src="assets/framework.svg" width="100%"></p>
<p align="center"><em>The Ground3 framework.</em></p>

## 📊 Results

### Main results on Ground3-Bench

F1-score (%). Zero-shot MLLMs are evaluated at IoU = 0.25 to avoid floor effects; models trained on Ground3-160K are evaluated at IoU = 0.5. Within dataset / Cross dataset: whether the reference and target of OPT→OPT come from the same optical dataset or from different ones. Ground3 has only 0.85B parameters (Florence-2-large: 0.78B).

<div align="center">
<table>
<tr><th rowspan="2"><sub>Model</sub></th><th colspan="3"><sub>OPT→OPT</sub></th><th rowspan="2"><sub>OPT→<br>SAR</sub></th><th rowspan="2"><sub>SAR→<br>OPT</sub></th><th rowspan="2"><sub>SAR→<br>SAR</sub></th><th rowspan="2"><sub>Visual<br>Overall</sub></th><th rowspan="2"><sub>TEXT→<br>OPT</sub></th><th rowspan="2"><sub>TEXT→<br>SAR</sub></th><th rowspan="2"><sub>Text<br>Overall</sub></th></tr>
<tr><th><sub>Within<br>dataset</sub></th><th><sub>Cross<br>dataset</sub></th><th><sub>Overall</sub></th></tr>
<tr><td colspan="11"><sub><em>Zero-shot MLLMs (IoU = 0.25)</em></sub></td></tr>
<tr><td><sub>Qwen3-VL-32B</sub></td><td align="center"><sub>18.2</sub></td><td align="center"><sub>10.9</sub></td><td align="center"><sub>17.3</sub></td><td align="center"><sub>0.1</sub></td><td align="center"><sub>1.9</sub></td><td align="center"><sub>0.1</sub></td><td align="center"><sub>16.7</sub></td><td align="center"><sub>12.3</sub></td><td align="center"><sub>0.0</sub></td><td align="center"><sub>9.1</sub></td></tr>
<tr><td><sub>InternVL3-78B</sub></td><td align="center"><sub>5.0</sub></td><td align="center"><sub>3.4</sub></td><td align="center"><sub>4.4</sub></td><td align="center"><sub>0.3</sub></td><td align="center"><sub>3.1</sub></td><td align="center"><sub>0.4</sub></td><td align="center"><sub>4.4</sub></td><td align="center"><sub>7.1</sub></td><td align="center"><sub>1.1</sub></td><td align="center"><sub>5.5</sub></td></tr>
<tr><td colspan="11"><sub><em>Trained on Ground3-160K (IoU = 0.5)</em></sub></td></tr>
<tr><td><sub>GeoChat</sub></td><td align="center"><sub>12.6</sub></td><td align="center"><sub>7.4</sub></td><td align="center"><sub>12.0</sub></td><td align="center"><sub>7.0</sub></td><td align="center"><sub>4.4</sub></td><td align="center"><sub>14.6</sub></td><td align="center"><sub>12.6</sub></td><td align="center"><sub>6.8</sub></td><td align="center"><sub>21.5</sub></td><td align="center"><sub>11.3</sub></td></tr>
<tr><td><sub>VHM</sub></td><td align="center"><sub>32.9</sub></td><td align="center"><sub>11.2</sub></td><td align="center"><sub>30.2</sub></td><td align="center"><sub>29.2</sub></td><td align="center"><sub>2.6</sub></td><td align="center"><sub>35.5</sub></td><td align="center"><sub>30.4</sub></td><td align="center"><sub>5.4</sub></td><td align="center"><sub>27.5</sub></td><td align="center"><sub>8.6</sub></td></tr>
<tr><td><sub>EarthDial</sub></td><td align="center"><sub>32.4</sub></td><td align="center"><sub>19.2</sub></td><td align="center"><sub>32.0</sub></td><td align="center"><sub>22.0</sub></td><td align="center"><sub>7.7</sub></td><td align="center"><sub>24.3</sub></td><td align="center"><sub>32.5</sub></td><td align="center"><sub>7.9</sub></td><td align="center"><sub>26.5</sub></td><td align="center"><sub>11.1</sub></td></tr>
<tr><td><sub>Qwen2.5-VL-3B</sub></td><td align="center"><sub>53.4</sub></td><td align="center"><sub>41.7</sub></td><td align="center"><sub>51.4</sub></td><td align="center"><sub>24.5</sub></td><td align="center"><sub>37.4</sub></td><td align="center"><sub>55.3</sub></td><td align="center"><sub>52.2</sub></td><td align="center"><sub>43.1</sub></td><td align="center"><sub>57.6</sub></td><td align="center"><sub>44.5</sub></td></tr>
<tr><td><sub>Qwen3-VL-2B</sub></td><td align="center"><sub>32.4</sub></td><td align="center"><sub>31.0</sub></td><td align="center"><sub>33.9</sub></td><td align="center"><sub>36.6</sub></td><td align="center"><sub>16.4</sub></td><td align="center"><sub>30.9</sub></td><td align="center"><sub>34.3</sub></td><td align="center"><sub>24.9</sub></td><td align="center"><sub>39.1</sub></td><td align="center"><sub>25.8</sub></td></tr>
<tr><td><sub>InternVL3.5-2B</sub></td><td align="center"><sub>55.7</sub></td><td align="center"><sub>48.7</sub></td><td align="center"><sub>55.9</sub></td><td align="center"><sub>73.1</sub></td><td align="center"><sub>35.8</sub></td><td align="center"><sub>63.5</sub></td><td align="center"><sub>57.6</sub></td><td align="center"><sub>33.1</sub></td><td align="center"><sub>64.3</sub></td><td align="center"><sub>38.7</sub></td></tr>
<tr><td><sub>Florence-2-large</sub></td><td align="center"><sub>69.3</sub></td><td align="center"><sub>50.3</sub></td><td align="center"><sub>66.4</sub></td><td align="center"><sub>82.1</sub></td><td align="center"><sub>56.7</sub></td><td align="center"><sub>77.8</sub></td><td align="center"><sub>67.6</sub></td><td align="center"><sub>65.3</sub></td><td align="center"><sub>78.1</sub></td><td align="center"><sub>66.1</sub></td></tr>
<tr><td><sub><b>Ground3 (Ours)</b></sub></td><td align="center"><sub><b>76.8</b></sub></td><td align="center"><sub><b>56.6</b></sub></td><td align="center"><sub><b>75.7</b></sub></td><td align="center"><sub><b>82.3</b></sub></td><td align="center"><sub><b>75.2</b></sub></td><td align="center"><sub><b>82.6</b></sub></td><td align="center"><sub><b>76.9</b></sub></td><td align="center"><sub><b>74.6</b></sub></td><td align="center"><sub><b>82.5</b></sub></td><td align="center"><sub><b>75.6</b></sub></td></tr>
</table>
</div>

### Ablation of the training stages

F1-score (%). All variants share the same Stage 1 warmup checkpoint. IoU / DIoU / MA denote the match score used in the soft-F1 reward of Stage 3.

| InfoNCE | Modality Experts | IoU | DIoU | MA | Visual | Text |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| | | | | | 67.6 | 66.1 |
| ✓ | | | | | 71.2 | 65.9 |
| | ✓ | | | | 68.6 | 58.2 |
| ✓ | ✓ | | | | 73.6 | 66.2 |
| ✓ | ✓ | ✓ | | | 76.3 | 75.0 |
| ✓ | ✓ | | ✓ | | <u>76.5</u> | **76.0** |
| ✓ | ✓ | | | ✓ | **76.9** | <u>75.6</u> |

### Reference Token Compression

<p align="center"><img src="assets/token_compression.svg" width="65%"></p>

Keeping 1/16 of the reference spatial tokens matches the full-token F1 (76.9) while cutting LLM computation by 48.4%.

### Qualitative comparison

<p align="center"><img src="assets/qualitative.jpg" width="80%"></p>
<p align="center"><em>First column: reference image with the reference object in red. Green: ground truth; yellow/cyan: predictions.</em></p>

## 🤗 Models and Datasets

| | HuggingFace | ModelScope |
|---|---|---|
| Ground3 (final model, MA-GRPO) | [BenQing2002/Ground3](https://huggingface.co/BenQing2002/Ground3) | [benqing/Ground3](https://modelscope.cn/models/benqing/Ground3) |
| Ground3-Train: Ground3-160K + OPT–SAR pair manifest (training set) | [BenQing2002/Ground3-Train](https://huggingface.co/datasets/BenQing2002/Ground3-Train) | [benqing/Ground3-160K](https://modelscope.cn/datasets/benqing/Ground3-160K) |
| Ground3-Bench (benchmark) | [BenQing2002/Ground3-Bench](https://huggingface.co/datasets/BenQing2002/Ground3-Bench) | [benqing/Ground3-Bench](https://modelscope.cn/datasets/benqing/Ground3-Bench) |

```python
# HuggingFace
from huggingface_hub import snapshot_download
model_dir = snapshot_download("BenQing2002/Ground3")

# ModelScope
from modelscope import snapshot_download
model_dir = snapshot_download("benqing/Ground3")
```

## 🛠️ Installation

```shell
git clone https://github.com/Yu-Ruiqing/Ground3.git
cd Ground3
conda create -n ground3 python=3.10
conda activate ground3
pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install -e .
```

## 📁 Data Preparation

All scripts are run from the repository root and, by default, read data from `../datasets` (a `datasets` folder next to this repository) and write checkpoints to `../output`. Every path can be overridden with environment variables (see the header of each script).

**1. Ground3-160K and Ground3-Bench.** One command downloads the images and annotations and rewrites the image paths in the JSON files to your local folder:

```shell
python tools/download_from_hf.py     # from HuggingFace (set HTTPS_PROXY or HF_ENDPOINT if needed)
python tools/download_from_ms.py     # or from ModelScope
```

**2. OPT–SAR pairs (Stage 2 only).** The paired images come from [M4-SAR](https://github.com/wchao0601/M4-SAR), [OpenEarthMap-SAR](https://github.com/cliffbb/OpenEarthMap-SAR), [SpaceNet6](https://spacenet.ai/sn6-challenge/) and [SpaceNet9](https://spacenet.ai/sn9-challenge/) and are not re-distributed. Download them into `../datasets/optsar/`, then run `python tools/build_opt_sar_pairs.py` to cut the SpaceNet9 scenes into patches and write the pair manifest.

The resulting layout:

```
../datasets/
├── DIOR/  DOTA/  LEVIR/  NWPU-VHR-10/  SARDet_100K/  SODA_A/   # images of Ground3-160K / Ground3-Bench
├── optsar/{M4-SAR, OpenEarthMap-SAR, SpaceNet6, SpaceNet9}/     # OPT–SAR images (Stage 2)
└── Ground3/
    ├── Ground3-160K/Ground3-160K.json            # training set (visual + text references)
    ├── Ground3-Bench/Ground3-Bench.json          # benchmark
    ├── Ground3-Bench/Ground3-Bench-cocogt.json   # benchmark ground truth (COCO format)
    └── OPT-SAR-pairs/OPT-SAR-pairs.json          # OPT–SAR pair manifest
```

The images come from public datasets and remain under their original licenses: [DIOR](https://gcheng-nwpu.github.io/), [DOTA](https://captain-whu.github.io/DOTA/), [LEVIR](https://levir.buaa.edu.cn/datasets/index.html), [NWPU VHR-10](https://gcheng-nwpu.github.io/), [SODA-A](https://shaunyuan22.github.io/SODA/) and [SARDet-100K](https://github.com/zcablii/SARDet_100K) for Ground3-160K / Ground3-Bench; [M4-SAR](https://github.com/wchao0601/M4-SAR), [OpenEarthMap-SAR](https://github.com/cliffbb/OpenEarthMap-SAR), [SpaceNet6](https://spacenet.ai/sn6-challenge/) and [SpaceNet9](https://spacenet.ai/sn9-challenge/) for the OPT–SAR pairs. Several of them are restricted to non-commercial / academic use; see the [dataset card](https://huggingface.co/datasets/BenQing2002/Ground3-Train) for the license of each source.

See [tools/README.md](tools/README.md) for all data scripts, including data preparation for the baseline MLLMs.

## 🚀 Training

All stages use an effective batch size of 32 (GPUs × per-device batch × gradient accumulation). Set `PYTHON_BIN` to use a specific python and `REPORT_TO=wandb` to log to wandb.

```shell
# Stage 1: reference-guided grounding warmup (Florence-2-large, 5 epochs, 2 GPUs)
CUDA_VISIBLE_DEVICES=0,1 bash scripts/stage1_warmup.sh

# Stage 2: contrastive alignment via modality experts (1 epoch, 4 GPUs)
MODEL_NAME_OR_PATH=../output/checkpoints/stage1_warmup/checkpoint-<step> \
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/stage2_alignment.sh

# Stage 3: MA-GRPO (20% of Ground3-160K, 2 GPUs)
SFT_CKPT=../output/checkpoints/stage2_alignment/checkpoint-<step> \
CUDA_VISIBLE_DEVICES=0,1 bash scripts/stage3_ma_grpo.sh
```

## 📈 Evaluation

```shell
# Ground3-Bench, visual + text references, sharded over GPUs
CKPT=<checkpoint> GPUS=0,1 bash scripts/eval_bench.sh

# Reference Token Compression: F1 and LLM FLOPs for different numbers of kept reference tokens
MODEL_CKPT=<checkpoint> CUDA_VISIBLE_DEVICES=0 bash scripts/eval_token_compression.sh
```

**Why 6,000 samples?** `Ground3-Bench.json` has 4,000 entries, 1,000 for each visual setting (OPT→OPT, OPT→SAR, SAR→OPT, SAR→SAR). The text settings reuse the 2,000 SAR→OPT and SAR→SAR entries with the reference image replaced by the category name, giving 1,000 TEXT→OPT and 1,000 TEXT→SAR samples (covering the six SAR categories: vehicle, ship, airplane, bridge, storage tank, harbor). In total, 4,000 visual + 2,000 text = 6,000 evaluated samples. Each sample is evaluated on its first reference category.

## 🗂️ Code Structure

| file | content |
|---|---|
| `lmmrotate/models/florence2/` | Florence-2 with OPT/SAR modality experts, alignment losses and reference token compression |
| `lmmrotate/dataset.py` | reference-guided SFT data, OPT–SAR pair data for alignment |
| `lmmrotate/train.py`, `lmmrotate/trainer.py` | Stage 1 and Stage 2 training |
| `lmmrotate/train_grpo.py`, `lmmrotate/dataset_grpo.py` | Stage 3 MA-GRPO |
| `lmmrotate/inference_reference_guided.py` | inference and F1 evaluation on Ground3-Bench |
| `lmmrotate/inference_compress_ablation.py` | Reference Token Compression |
| `tools/` | data download, OPT–SAR pair construction, data preparation for the baseline MLLMs ([details](tools/README.md)) |

## 📝 Citation

If you find Ground3 useful, please consider citing:

```bibtex
@inproceedings{ground3,
  title     = {Ground3: Large Multimodal Model for Grounded Detection across Optical, SAR, and Text Modalities},
  author    = {Yu, Ruiqing and Pan, Jiancheng and Liu, Yanxing and Wang, Jiuniu and Xu, Wenjia},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 📄 License

- **Code**: [Apache-2.0](LICENSE).
- **Model weights** and **Ground3 annotations** (Ground3-160K, Ground3-Bench, OPT–SAR pair manifest): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), since most of the source images are restricted to non-commercial use.
- **Images**: each keeps the license of its source dataset (see the [dataset card](https://huggingface.co/datasets/BenQing2002/Ground3-Train)).

## 🙏 Acknowledgements

This codebase is built on [LMMRotate](https://github.com/Li-Qingyun/mllm-mmrotate) and [Florence-2](https://huggingface.co/microsoft/Florence-2-large). We thank the authors for their excellent work.
