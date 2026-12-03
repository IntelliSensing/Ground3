<div align="center">

<h1>Ground3: Large Multimodal Model for Grounded Detection across Optical, SAR, and Text Modalities</h1>

Ruiqing Yu, Jiancheng Pan, Yanxing Liu, Jiuniu Wang, Wenjia Xu

<!-- TODO: affiliations -->

**AAAI 2027**

<!-- TODO: replace "#" with the real links -->
<a href="#"><img src="https://img.shields.io/badge/Paper-AAAI%202027-blue" alt="Paper"></a>
<a href="#"><img src="https://img.shields.io/badge/arXiv-coming%20soon-b31b1b?logo=arxiv" alt="arXiv"></a>
<a href="#"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Model%20%26%20Data-ffc107" alt="HuggingFace"></a>
<a href="#"><img src="https://img.shields.io/badge/ModelScope-Model%20%26%20Data-624aff" alt="ModelScope"></a>

</div>

## 📢 News

- **[2026.12.01]** 🎉 Ground3 has been accepted to **AAAI 2027**!
- **[2026.12]** The training and evaluation code is released. Models and datasets are coming soon.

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

F1-score (%) on Ground3-Bench. Zero-shot MLLMs are evaluated at IoU = 0.25 to avoid floor effects; models fine-tuned on Ground3-160K are evaluated at IoU = 0.5. See the paper for within-/cross-dataset results.

| Model | Params | OPT→OPT | OPT→SAR | SAR→OPT | SAR→SAR | **Visual** | TEXT→OPT | TEXT→SAR | **Text** |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| *Zero-shot (IoU = 0.25)* | | | | | | | | | |
| Qwen3-VL-32B | 32B | 17.3 | 0.1 | 1.9 | 0.1 | 16.7 | 12.3 | 0.0 | 9.1 |
| InternVL3-78B | 78B | 4.4 | 0.3 | 3.1 | 0.4 | 4.4 | 7.1 | 1.1 | 5.5 |
| *Fine-tuned (IoU = 0.5)* | | | | | | | | | |
| GeoChat | 7B | 12.0 | 7.0 | 4.4 | 14.6 | 12.6 | 6.8 | 21.5 | 11.3 |
| VHM | 7B | 30.2 | 29.2 | 2.6 | 35.5 | 30.4 | 5.4 | 27.5 | 8.6 |
| EarthDial | 4B | 32.0 | 22.0 | 7.7 | 24.3 | 32.5 | 7.9 | 26.5 | 11.1 |
| Qwen2.5-VL-3B | 3B | 51.4 | 24.5 | 37.4 | 55.3 | 52.2 | 43.1 | 57.6 | 44.5 |
| Qwen3-VL-2B | 2B | 33.9 | 36.6 | 16.4 | 30.9 | 34.3 | 24.9 | 39.1 | 25.8 |
| InternVL3.5-2B | 2B | 55.9 | 73.1 | 35.8 | 63.5 | 57.6 | 33.1 | 64.3 | 38.7 |
| Florence-2-large | 0.78B | 66.4 | 82.1 | 56.7 | 77.8 | 67.6 | 65.3 | 78.1 | 66.1 |
| **Ground3 (Ours)** | 0.85B | **75.7** | **82.3** | **75.2** | **82.6** | **76.9** | **74.6** | **82.5** | **75.6** |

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
| Ground3 (final model) | coming soon | coming soon |
| Ground3-160K (training set) | coming soon | coming soon |
| Ground3-Bench (benchmark) | coming soon | coming soon |
| OPT–SAR pairs (Stage 2 alignment) | coming soon | coming soon |

## 🛠️ Installation

```shell
git clone https://github.com/<org>/Ground3.git
cd Ground3
conda create -n ground3 python=3.10
conda activate ground3
pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install -e .
```

## 📁 Data Preparation

All scripts are run from the repository root and, by default, read data from `../datasets` and write checkpoints to `../output`. Every path can be overridden with environment variables (see the header of each script).

```
../datasets/Ground3/
├── Ground3-160K/Ground3-160K.json            # training set (visual + text references)
├── Ground3-Bench/Ground3-Bench.json          # benchmark
├── Ground3-Bench/Ground3-Bench-cocogt.json   # benchmark ground truth (COCO format)
└── OPT-SAR-pairs/OPT-SAR-pairs.json          # paired OPT/SAR images for Stage 2
```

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

## 🗂️ Code Structure

| file | content |
|---|---|
| `lmmrotate/models/florence2/` | Florence-2 with OPT/SAR modality experts, alignment losses and reference token compression |
| `lmmrotate/dataset.py` | reference-guided SFT data, OPT–SAR pair data for alignment |
| `lmmrotate/train.py`, `lmmrotate/trainer.py` | Stage 1 and Stage 2 training |
| `lmmrotate/train_grpo.py`, `lmmrotate/dataset_grpo.py` | Stage 3 MA-GRPO |
| `lmmrotate/inference_reference_guided.py` | inference and F1 evaluation on Ground3-Bench |
| `lmmrotate/inference_compress_ablation.py` | Reference Token Compression |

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

## 🙏 Acknowledgements

This codebase is built on [LMMRotate](https://github.com/Li-Qingyun/mllm-mmrotate) and [Florence-2](https://huggingface.co/microsoft/Florence-2-large). We thank the authors for their excellent work.
