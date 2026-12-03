#!/bin/bash
# Training-free Reference Token Compression on Ground3-Bench.
# Keeps the global reference token plus the top-K spatial reference tokens ranked by
# similarity to the target image's global token (similarity_target_avg), and reports
# F1 and LLM FLOPs for each K.
#
#   MODEL_CKPT=<checkpoint> CUDA_VISIBLE_DEVICES=0 bash scripts/eval_token_compression.sh
set -e

MODEL_CKPT=${MODEL_CKPT:?set MODEL_CKPT to a checkpoint directory}
SAVE_DIR=${SAVE_DIR:-../output/eval/token_compression}
SPATIAL_TOKENS=${SPATIAL_TOKENS:-"0 16 64 256 1024"}
COMPRESS_MODE=${COMPRESS_MODE:-similarity_target_avg}   # none | region | random | visionzip | similarity_reference_avg | similarity_target_avg
PYTHON_BIN=${PYTHON_BIN:-python}

set -x
PYTHONPATH=".:${PYTHONPATH:-}" "${PYTHON_BIN}" lmmrotate/inference_compress_ablation.py \
    --mode flops \
    --prompt_type bbox \
    --model_ckpt "${MODEL_CKPT}" \
    --save_dir "${SAVE_DIR}" \
    --compress_mode "${COMPRESS_MODE}" \
    --global_token 1 \
    --spatial_tokens ${SPATIAL_TOKENS}
