<div align="center">

<h1><img src="assets/logo.svg" width="140" alt="Ground3 logo"><br>Ground3: Large Multimodal Model for Grounded<br>Detection across Optical, SAR, and Text Modalities<br><sub>[AAAI-2027]</sub></h1>

[Ruiqing Yu](https://intellisensing.github.io/our-team/ruiqing-yu/)<sup>1,2</sup>, [Jiancheng Pan](https://jianchengpan.space)<sup>3</sup>, [Yanxing Liu](https://yanxingliu.github.io/)<sup>4</sup>, [Jiuniu Wang](https://jiuniu.ruantang.top/)<sup>5</sup>, [Wenjia Xu](https://teacher.bupt.edu.cn/xuwenjia/zh_CN/index.htm)<sup>1,2*</sup><br>
<picture><source media="(prefers-color-scheme: dark)" srcset="assets/affiliations-dark.png"><img src="assets/affiliations-light.png" width="720" alt="Beijing University of Posts and Telecommunications, Beijing Key Laboratory of Convergent Communications and Networking Technologies in LEO Satellite Systems, Tsinghua University, Ant Consumer Finance, and City University of Hong Kong"></picture><br>
<sup>1</sup>State Key Laboratory of Networking and Switching Technology, Beijing University of Posts and Telecommunications<br>
<sup>2</sup>Beijing Key Laboratory of Convergent Communications and Networking Technologies in LEO Satellite Systems<br>
<sup>3</sup>Tsinghua University&emsp;<sup>4</sup>Chongqing Ant Consumer Finance Co., Ltd.&emsp;<sup>5</sup>City University of Hong Kong<br>
<sup>*</sup>Corresponding author

<picture><img src="https://img.shields.io/badge/Paper-AAAI%202027-blue" alt="Paper"></picture>
<a href="https://arxiv.org/abs/2612.11050"><img src="https://img.shields.io/badge/arXiv-2612.11050-b31b1b?logo=arxiv" alt="arXiv"></a>
<a href="https://intellisensing.github.io/publications/ground3/"><img src="https://img.shields.io/badge/Project-Page-1f6feb" alt="Project Page"></a>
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

- **[2026.12.07]** 📄 The paper (with appendix) is available on [arXiv](https://arxiv.org/abs/2612.11050).
- **[2026.12.03]** 🔥 The code, model weights, training data (Ground3-160K and the OPT–SAR pairs) and Ground3-Bench are released! Weights and data are available on HuggingFace and ModelScope.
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

F1-score (%) on Ground3-Bench under visual and text references for two groups of models: (1) zero-shot MLLMs, evaluated at IoU = 0.25 to avoid floor effects, and (2) models trained on Ground3-160K (all fine-tuned from pretrained checkpoints), evaluated at IoU = 0.5. Within-/Cross-dataset indicate whether the reference and target images share the same optical source dataset; Cross-modal pairs different reference and target modalities; Mixed marks SAR→SAR, as SARDet-100K blends multiple SAR sources. Best per column in **bold**.

<div align="center">
<table>
<tr><th valign="middle" rowspan="3"><sub>Model</sub></th><th valign="middle" colspan="7"><sub>Visual Reference</sub></th><th valign="middle" colspan="3"><sub>Text Reference</sub></th></tr>
<tr><th valign="middle" colspan="3"><sub>OPT→OPT</sub></th><th valign="middle"><sub>OPT→<br>SAR</sub></th><th valign="middle"><sub>SAR→<br>OPT</sub></th><th valign="middle"><sub>SAR→<br>SAR</sub></th><th valign="middle" rowspan="2"><sub>Overall</sub></th><th valign="middle"><sub>TEXT→<br>OPT</sub></th><th valign="middle"><sub>TEXT→<br>SAR</sub></th><th valign="middle" rowspan="2"><sub>Overall</sub></th></tr>
<tr><td valign="middle" align="center"><sub><i>Within-<br>dataset</i></sub></td><td valign="middle" align="center"><sub><i>Cross-<br>dataset</i></sub></td><td valign="middle" align="center"><sub><i>Overall</i></sub></td><td valign="middle" align="center"><sub><i>Cross-<br>modal</i></sub></td><td valign="middle" align="center"><sub><i>Cross-<br>modal</i></sub></td><td valign="middle" align="center"><sub><i>Mixed</i></sub></td><td valign="middle" align="center"><sub><i>Cross-<br>modal</i></sub></td><td valign="middle" align="center"><sub><i>Cross-<br>modal</i></sub></td></tr>
<tr><td valign="middle" colspan="11"><sub><code>MLLM for Zero-Shot (IoU=0.25)</code></sub></td></tr>
<tr><td valign="middle"><sub>Qwen3-VL-32B</sub></td><td valign="middle" align="center"><sub>18.2</sub></td><td valign="middle" align="center"><sub>10.9</sub></td><td valign="middle" align="center"><sub>17.3</sub></td><td valign="middle" align="center"><sub>0.1</sub></td><td valign="middle" align="center"><sub>1.9</sub></td><td valign="middle" align="center"><sub>0.1</sub></td><td valign="middle" align="center"><sub>16.7</sub></td><td valign="middle" align="center"><sub>12.3</sub></td><td valign="middle" align="center"><sub>0.0</sub></td><td valign="middle" align="center"><sub>9.1</sub></td></tr>
<tr><td valign="middle"><sub>InternVL3-78B</sub></td><td valign="middle" align="center"><sub>5.0</sub></td><td valign="middle" align="center"><sub>3.4</sub></td><td valign="middle" align="center"><sub>4.4</sub></td><td valign="middle" align="center"><sub>0.3</sub></td><td valign="middle" align="center"><sub>3.1</sub></td><td valign="middle" align="center"><sub>0.4</sub></td><td valign="middle" align="center"><sub>4.4</sub></td><td valign="middle" align="center"><sub>7.1</sub></td><td valign="middle" align="center"><sub>1.1</sub></td><td valign="middle" align="center"><sub>5.5</sub></td></tr>
<tr><td valign="middle" colspan="11"><sub><code>Trained Models (IoU=0.5)</code></sub></td></tr>
<tr><td valign="middle"><sub>GeoChat</sub></td><td valign="middle" align="center"><sub>12.6</sub></td><td valign="middle" align="center"><sub>7.4</sub></td><td valign="middle" align="center"><sub>12.0</sub></td><td valign="middle" align="center"><sub>7.0</sub></td><td valign="middle" align="center"><sub>4.4</sub></td><td valign="middle" align="center"><sub>14.6</sub></td><td valign="middle" align="center"><sub>12.6</sub></td><td valign="middle" align="center"><sub>6.8</sub></td><td valign="middle" align="center"><sub>21.5</sub></td><td valign="middle" align="center"><sub>11.3</sub></td></tr>
<tr><td valign="middle"><sub>VHM</sub></td><td valign="middle" align="center"><sub>32.9</sub></td><td valign="middle" align="center"><sub>11.2</sub></td><td valign="middle" align="center"><sub>30.2</sub></td><td valign="middle" align="center"><sub>29.2</sub></td><td valign="middle" align="center"><sub>2.6</sub></td><td valign="middle" align="center"><sub>35.5</sub></td><td valign="middle" align="center"><sub>30.4</sub></td><td valign="middle" align="center"><sub>5.4</sub></td><td valign="middle" align="center"><sub>27.5</sub></td><td valign="middle" align="center"><sub>8.6</sub></td></tr>
<tr><td valign="middle"><sub>EarthDial</sub></td><td valign="middle" align="center"><sub>32.4</sub></td><td valign="middle" align="center"><sub>19.2</sub></td><td valign="middle" align="center"><sub>32.0</sub></td><td valign="middle" align="center"><sub>22.0</sub></td><td valign="middle" align="center"><sub>7.7</sub></td><td valign="middle" align="center"><sub>24.3</sub></td><td valign="middle" align="center"><sub>32.5</sub></td><td valign="middle" align="center"><sub>7.9</sub></td><td valign="middle" align="center"><sub>26.5</sub></td><td valign="middle" align="center"><sub>11.1</sub></td></tr>
<tr><td valign="middle"><sub>Qwen2.5-VL-3B</sub></td><td valign="middle" align="center"><sub>53.4</sub></td><td valign="middle" align="center"><sub>41.7</sub></td><td valign="middle" align="center"><sub>51.4</sub></td><td valign="middle" align="center"><sub>24.5</sub></td><td valign="middle" align="center"><sub>37.4</sub></td><td valign="middle" align="center"><sub>55.3</sub></td><td valign="middle" align="center"><sub>52.2</sub></td><td valign="middle" align="center"><sub>43.1</sub></td><td valign="middle" align="center"><sub>57.6</sub></td><td valign="middle" align="center"><sub>44.5</sub></td></tr>
<tr><td valign="middle"><sub>Qwen3-VL-2B</sub></td><td valign="middle" align="center"><sub>32.4</sub></td><td valign="middle" align="center"><sub>31.0</sub></td><td valign="middle" align="center"><sub>33.9</sub></td><td valign="middle" align="center"><sub>36.6</sub></td><td valign="middle" align="center"><sub>16.4</sub></td><td valign="middle" align="center"><sub>30.9</sub></td><td valign="middle" align="center"><sub>34.3</sub></td><td valign="middle" align="center"><sub>24.9</sub></td><td valign="middle" align="center"><sub>39.1</sub></td><td valign="middle" align="center"><sub>25.8</sub></td></tr>
<tr><td valign="middle"><sub>InternVL3.5-2B</sub></td><td valign="middle" align="center"><sub>55.7</sub></td><td valign="middle" align="center"><sub>48.7</sub></td><td valign="middle" align="center"><sub>55.9</sub></td><td valign="middle" align="center"><sub>73.1</sub></td><td valign="middle" align="center"><sub>35.8</sub></td><td valign="middle" align="center"><sub>63.5</sub></td><td valign="middle" align="center"><sub>57.6</sub></td><td valign="middle" align="center"><sub>33.1</sub></td><td valign="middle" align="center"><sub>64.3</sub></td><td valign="middle" align="center"><sub>38.7</sub></td></tr>
<tr><td valign="middle"><sub>Florence-2-large</sub></td><td valign="middle" align="center"><sub>69.3</sub></td><td valign="middle" align="center"><sub>50.3</sub></td><td valign="middle" align="center"><sub>66.4</sub></td><td valign="middle" align="center"><sub>82.1</sub></td><td valign="middle" align="center"><sub>56.7</sub></td><td valign="middle" align="center"><sub>77.8</sub></td><td valign="middle" align="center"><sub>67.6</sub></td><td valign="middle" align="center"><sub>65.3</sub></td><td valign="middle" align="center"><sub>78.1</sub></td><td valign="middle" align="center"><sub>66.1</sub></td></tr>
<tr><td valign="middle"><sub><b>Ground3 (Ours)</b></sub></td><td valign="middle" align="center"><sub><b>76.8</b></sub></td><td valign="middle" align="center"><sub><b>56.6</b></sub></td><td valign="middle" align="center"><sub><b>75.7</b></sub></td><td valign="middle" align="center"><sub><b>82.3</b></sub></td><td valign="middle" align="center"><sub><b>75.2</b></sub></td><td valign="middle" align="center"><sub><b>82.6</b></sub></td><td valign="middle" align="center"><sub><b>76.9</b></sub></td><td valign="middle" align="center"><sub><b>74.6</b></sub></td><td valign="middle" align="center"><sub><b>82.5</b></sub></td><td valign="middle" align="center"><sub><b>75.6</b></sub></td></tr>
</table>
</div>

### Ablation of the training stages

**Ablation of Stage-2 contrastive alignment and Stage-3 policy-optimization designs.** F1-score (%); all variants share the same Stage-1 warmup checkpoint. IoU, DIoU, MA denote how the match score in the soft-F1 reward is computed during GRPO. Best per column is **bold**; second-best is <u>underlined</u>.

<div align="center">
<table>
<tr><th valign="middle" colspan="2"><sub>Stage 2: Contrastive Alignment</sub></th><th valign="middle" colspan="3"><sub>Stage 3: GRPO Reward</sub></th><th valign="middle" colspan="2"><sub>Overall F1</sub></th></tr>
<tr><th valign="middle"><sub>InfoNCE</sub></th><th valign="middle"><sub>ModalityFFN</sub></th><th valign="middle"><sub>IoU</sub></th><th valign="middle"><sub>DIoU</sub></th><th valign="middle"><sub>MA</sub></th><th valign="middle"><sub>Visual</sub></th><th valign="middle"><sub>Text</sub></th></tr>
<tr><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>67.6</sub></td><td align="center" valign="middle"><sub>66.1</sub></td></tr>
<tr><td align="center" valign="middle"><sub>✓</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>71.2</sub></td><td align="center" valign="middle"><sub>65.9</sub></td></tr>
<tr><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>✓</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>68.6</sub></td><td align="center" valign="middle"><sub>58.2</sub></td></tr>
<tr><td align="center" valign="middle"><sub>✓</sub></td><td align="center" valign="middle"><sub>✓</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>73.6</sub></td><td align="center" valign="middle"><sub>66.2</sub></td></tr>
<tr><td align="center" valign="middle"><sub>✓</sub></td><td align="center" valign="middle"><sub>✓</sub></td><td align="center" valign="middle"><sub>✓</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>76.3</sub></td><td align="center" valign="middle"><sub>75.0</sub></td></tr>
<tr><td align="center" valign="middle"><sub>✓</sub></td><td align="center" valign="middle"><sub>✓</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>✓</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub><u>76.5</u></sub></td><td align="center" valign="middle"><sub><b>76.0</b></sub></td></tr>
<tr><td align="center" valign="middle"><sub>✓</sub></td><td align="center" valign="middle"><sub>✓</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>–</sub></td><td align="center" valign="middle"><sub>✓</sub></td><td align="center" valign="middle"><sub><b>76.9</b></sub></td><td align="center" valign="middle"><sub><u>75.6</u></sub></td></tr>
</table>
</div>

### Reference Token Compression

<p align="center"><img src="assets/token_compression.svg" width="65%"></p>

**Effect of training-free reference token compression.** Visual-reference overall F1 under different retained spatial-token budgets and selection strategies; circle size denotes LLM GFLOPs. Dashed lines denote retaining all reference tokens (Full) or only the global token (Global).

Cosine selection is substantially more robust than random selection and VisionZip under compact token budgets: at 1/64, cosine achieves 73.2 overall F1, versus 47.7 (random) and 42.8 (VisionZip). Retaining 1/16 of reference spatial tokens yields 76.9 overall F1, matching the full-token result at the reported precision, while reducing LLM GFLOPs from 1231.60 to 635.89 (48.4%).

### Qualitative comparison

<p align="center"><img src="assets/qualitative.jpg" width="80%"></p>
<p align="center"><em><b>Qualitative comparison with fine-tuned models.</b> First column: reference image, with reference object highlighted in red; remaining columns: predictions from each model. Green: ground truth; yellow/cyan: predictions (distinct colors per category in multi-category examples), with per-example F1 (IoU = 0.5) below.</em></p>

## 🤗 Models and Datasets

| | HuggingFace | ModelScope |
|---|---|---|
| Ground3 | [BenQing2002/Ground3](https://huggingface.co/BenQing2002/Ground3) | [benqing/Ground3](https://modelscope.cn/models/benqing/Ground3) |
| Ground3-Train: Ground3-160K + OPT–SAR pairs (training set) | [BenQing2002/Ground3-Train](https://huggingface.co/datasets/BenQing2002/Ground3-Train) | [benqing/Ground3-160K](https://modelscope.cn/datasets/benqing/Ground3-160K) |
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
git clone https://github.com/IntelliSensing/Ground3.git
cd Ground3
conda create -n ground3 python=3.10
conda activate ground3
pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install flash-attn==2.7.2.post1 --no-build-isolation  # needs torch installed first; only used for training
pip install -e .
```

## 📁 Data Preparation

All scripts are run from the repository root and, by default, read data from `../datasets` (a `datasets` folder next to this repository) and write checkpoints to `../output`. Every path can be overridden with environment variables (see the header of each script).

One command downloads the images and annotations and rewrites the image paths in the JSON files to your local folder:

```shell
python tools/download_from_hf.py     # from HuggingFace (set HTTPS_PROXY or HF_ENDPOINT if needed)
python tools/download_from_ms.py     # or from ModelScope
```

Use `160k`, `optsar` or `bench` as an argument to download only one part. The OPT–SAR pairs (`optsar`, ~50 GB, Stage 2 only) contain only the 64K image pairs used by Ground3, taken from [M4-SAR](https://github.com/wchao0601/M4-SAR), [OpenEarthMap-SAR](https://github.com/cliffbb/OpenEarthMap-SAR), [SpaceNet6](https://spacenet.ai/sn6-challenge/) and [SpaceNet9](https://spacenet.ai/sn9-challenge/) in their original format; they are not the complete original datasets.

The resulting layout:

```
../datasets/
├── DIOR/  DOTA/  LEVIR/  NWPU-VHR-10/  SARDet_100K/  SODA_A/   # images of Ground3-160K / Ground3-Bench
├── optsar/{M4-SAR, OpenEarthMap-SAR, SpaceNet6, SpaceNet9}/     # OPT–SAR pair images (Stage 2)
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
@inproceedings{yu2027ground3,
  title     = {{Ground3}: Large Multimodal Model for Grounded Detection across Optical, {SAR}, and Text Modalities},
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
