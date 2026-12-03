#!/bin/bash
# Stage 3: Modality-Aware GRPO (MA-GRPO) from the Stage 2 checkpoint, on 20% of Ground3-160K.
#   Reward: multi-instance soft-F1, IoU-based for OPT targets and DIoU-based for SAR targets (REWARD_GEOM=sar_diou).
# The MoE options must match the Stage 2 checkpoint (OPT/SAR experts, hard-routed by modality).
# Effective batch = 2 GPUs x 1 x 16 = 32. Group size 4.
#
#   SFT_CKPT=<stage-2 checkpoint> CUDA_VISIBLE_DEVICES=0,1 bash scripts/stage3_ma_grpo.sh
set -e

SFT_CKPT=${SFT_CKPT:?set SFT_CKPT to the Stage 2 checkpoint}
REWARD_GEOM=${REWARD_GEOM:-sar_diou}
RUN_NAME=${RUN_NAME:-stage3_ma_grpo_${REWARD_GEOM}}
DATA_PATH=${DATA_PATH:-../datasets/Ground3/Ground3-160K/Ground3-160K.json}
OUTPUT_DIR=${OUTPUT_DIR:-../output/checkpoints/${RUN_NAME}}
NPROC_PER_NODE=${NPROC_PER_NODE:-2}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-1}
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-16}
DATA_FRACTION=${DATA_FRACTION:-0.2}
GROUP_SIZE=${GROUP_SIZE:-4}
LR=${LR:-5e-7}
MOE_BLOCK_INDS=${MOE_BLOCK_INDS:-"[[0],[0],[0,2,4,6,8],[0]]"}
PYTHON_BIN=${PYTHON_BIN:-python}
REPORT_TO=${REPORT_TO:-none}

set -x
PYTHONPATH=".:${PYTHONPATH:-}" ACCELERATE_CPU_AFFINITY=0 "${PYTHON_BIN}" -m torch.distributed.run \
    --nnodes=1 --nproc-per-node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT:-29504}" \
    -m lmmrotate.train_grpo \
    --deepspeed ./lmmrotate/deepspeed_config/zero2.json \
    --model_name_or_path "${SFT_CKPT}" \
    --image_square_length 1024 \
    --language_model_max_length 4096 \
    --data_type "REFERENCE_GUIDED" \
    --visual_prompt_type "random" \
    --data_path "${DATA_PATH}" \
    --image_folder "" \
    --bf16 True \
    --attn_implementation "flash_attention_2" \
    --output_dir "${OUTPUT_DIR}" \
    --num_train_epochs 1 \
    --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}" \
    --save_strategy "steps" \
    --save_steps 400 \
    --mode_weights "2,2,1" \
    --MoE_Block_inds "${MOE_BLOCK_INDS}" \
    --num_experts 2 \
    --modality_ffn True \
    --ref_compress_mode "none" \
    --freeze_vision True \
    --learning_rate "${LR}" \
    --weight_decay 0.0 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --gradient_checkpointing False \
    --dataloader_num_workers 2 \
    --report_to "${REPORT_TO}" \
    --run_name "${RUN_NAME}" \
    --num_samples "${GROUP_SIZE}" \
    --temperature 1.0 \
    --top_p 0.95 \
    --max_new_tokens 1024 \
    --beta 0.04 \
    --epsilon 0.2 \
    --advantage_std_eps 1e-4 \
    --reward_geom "${REWARD_GEOM}" \
    --iou_power 1.0 \
    --data_fraction "${DATA_FRACTION}"
