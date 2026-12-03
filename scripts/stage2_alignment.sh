#!/bin/bash
# Stage 2: Contrastive Alignment via Modality Experts (1 epoch from the Stage 1 checkpoint).
#   - Multi-level InfoNCE on paired OPT/SAR images; optical features are stop-gradient targets.
#   - OPT/SAR expert FFNs in the DaViT vision tower, hard-routed by image modality.
#   - One alignment micro-batch per optimizer step (OPT_SAR_MIX_RATIO = 1 / GRAD_ACCUM_STEPS).
# Effective batch = 4 GPUs x 1 x 8 = 32.
#
#   MODEL_NAME_OR_PATH=<stage-1 checkpoint> bash scripts/stage2_alignment.sh
set -e

RUN_NAME=${RUN_NAME:-stage2_alignment}
MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:?set MODEL_NAME_OR_PATH to the Stage 1 checkpoint}
DATA_PATH=${DATA_PATH:-../datasets/Ground3/Ground3-160K/Ground3-160K.json}
OPT_SAR_MANIFEST=${OPT_SAR_MANIFEST:-../datasets/Ground3/OPT-SAR-pairs/OPT-SAR-pairs.json}
OUTPUT_DIR=${OUTPUT_DIR:-../output/checkpoints/${RUN_NAME}}
NPROC_PER_NODE=${NPROC_PER_NODE:-4}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-1}
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-8}
OPT_SAR_MIX_RATIO=${OPT_SAR_MIX_RATIO:-0.125}
OPT_SAR_ALIGN_BATCH_SIZE=${OPT_SAR_ALIGN_BATCH_SIZE:-2}
OPT_SAR_ALIGN_WEIGHT=${OPT_SAR_ALIGN_WEIGHT:-0.5}
OPT_SAR_INFONCE_TEMP=${OPT_SAR_INFONCE_TEMP:-0.1}
MOE_BLOCK_INDS=${MOE_BLOCK_INDS:-"[[0],[0],[0,2,4,6,8],[0]]"}
MODALITY_FFN=${MODALITY_FFN:-True}
PYTHON_BIN=${PYTHON_BIN:-python}
REPORT_TO=${REPORT_TO:-none}

set -x
PYTHONPATH=".:${PYTHONPATH:-}" ACCELERATE_CPU_AFFINITY=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"${PYTHON_BIN}" -m torch.distributed.run \
    --nnodes=1 --nproc-per-node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT:-29521}" \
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
    --num_train_epochs 1 \
    --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}" \
    --eval_strategy "no" \
    --save_strategy "epoch" \
    --MoE_Block_inds "${MOE_BLOCK_INDS}" \
    --modality_ffn "${MODALITY_FFN}" \
    --num_experts 2 \
    --mode_weights "2,2,1" \
    --ref_compress_mode "none" \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --gradient_checkpointing False \
    --remove_unused_columns False \
    --dataloader_num_workers 4 \
    --report_to "${REPORT_TO}" \
    --run_name "${RUN_NAME}" \
    --opt_sar_manifest "${OPT_SAR_MANIFEST}" \
    --opt_sar_mix_ratio "${OPT_SAR_MIX_RATIO}" \
    --opt_sar_align_weight "${OPT_SAR_ALIGN_WEIGHT}" \
    --opt_sar_detach_optical True \
    --opt_sar_exclude_global_token True \
    --opt_sar_use_infonce True \
    --opt_sar_infonce_temp "${OPT_SAR_INFONCE_TEMP}" \
    --opt_sar_align_batch_size "${OPT_SAR_ALIGN_BATCH_SIZE}"
