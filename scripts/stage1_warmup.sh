#!/bin/bash
# Stage 1: reference-guided grounding warmup (SFT from Florence-2-large, 5 epochs).
# Effective batch = NPROC_PER_NODE x PER_DEVICE_BATCH_SIZE x GRAD_ACCUM_STEPS = 32.
#
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/stage1_warmup.sh
set -e

RUN_NAME=${RUN_NAME:-stage1_warmup}
MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-microsoft/Florence-2-large}
DATA_PATH=${DATA_PATH:-../datasets/Ground3/Ground3-160K/Ground3-160K.json}
OUTPUT_DIR=${OUTPUT_DIR:-../output/checkpoints/${RUN_NAME}}
NPROC_PER_NODE=${NPROC_PER_NODE:-2}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-2}
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-8}
PYTHON_BIN=${PYTHON_BIN:-python}
REPORT_TO=${REPORT_TO:-none}

set -x
PYTHONPATH=".:${PYTHONPATH:-}" ACCELERATE_CPU_AFFINITY=0 "${PYTHON_BIN}" -m torch.distributed.run \
    --nnodes=1 --nproc-per-node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT:-29501}" \
    -m lmmrotate.train \
    --deepspeed ./lmmrotate/deepspeed_config/zero2.json \
    --model_name_or_path "${MODEL_NAME_OR_PATH}" \
    --image_square_length 1024 \
    --language_model_max_length 4096 \
    --data_type "REFERENCE_GUIDED" \
    --visual_prompt_type "random" \
    --data_path "${DATA_PATH}" \
    --image_folder "" \
    --fp16 True \
    --attn_implementation "flash_attention_2" \
    --output_dir "${OUTPUT_DIR}" \
    --num_train_epochs 5 \
    --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}" \
    --eval_strategy "no" \
    --save_strategy "epoch" \
    --MoE_Block_inds "[[],[],[],[]]" \
    --mode_weights "2,2,1" \
    --ref_compress_mode "none" \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --gradient_checkpointing "${GRADIENT_CHECKPOINTING:-False}" \
    --dataloader_num_workers 4 \
    --report_to "${REPORT_TO}" \
    --run_name "${RUN_NAME}"
