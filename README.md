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

Ground3 studies **multimodal reference-guided grounding** in remote sensing: given a *reference* and a *target* image, the model localizes **all instances of the referenced category** in the target. The reference can be

- a **visual reference**: an object marked in another image, which may be **optical (OPT)** or **SAR**, or
- a **text reference**: a category name.

This yields six reference–target settings: OPT→OPT, OPT→SAR, SAR→OPT, SAR→SAR, TEXT→OPT and TEXT→SAR.

**Highlights**

- **Ground3-Bench**: a manually verified benchmark covering the six reference–target settings. **Ground3-160K**: a large-scale training set with both visual and text references.
- **Three-stage training** on top of Florence-2-large:
  1. **Reference-guided grounding warmup** (SFT) establishes the basic task capability.
  2. **Contrastive Alignment via Modality Experts**: multi-level InfoNCE pulls SAR features toward stop-gradient optical targets on paired OPT–SAR images. OPT/SAR expert FFNs in the vision tower absorb the interference between alignment and grounding.
  3. **Modality-Aware GRPO (MA-GRPO)** optimizes box-level localization directly with a multi-instance soft-F1 reward. The reward uses IoU for OPT targets and DIoU for SAR targets.
- **Reference Token Compression**: a training-free strategy that discards background-dominated reference tokens.

## 📊 Results

On Ground3-Bench, Ground3 reaches **76.9 / 75.6** overall F1 (IoU 0.5) under visual / text references. This is **+9.3 / +9.5** points over the strongest fine-tuned baseline. Reference Token Compression cuts LLM computation by **48.4%** while matching the full-token F1. See the paper for per-setting results.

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
