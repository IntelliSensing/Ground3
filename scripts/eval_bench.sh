#!/bin/bash
# Evaluate a checkpoint on Ground3-Bench (visual + text references), sharded over GPUs.
# Each GPU predicts one shard; predictions are merged and F1 (IoU 0.5) is computed once.
#
#   CKPT=<checkpoint> GPUS=0,1 bash scripts/eval_bench.sh
set -e

CKPT=${CKPT:?set CKPT to a checkpoint directory}
SAVE_DIR=${SAVE_DIR:-../output/eval/$(basename "$(dirname "${CKPT}")")/$(basename "${CKPT}")}
DATA_FILE=${DATA_FILE:-../datasets/Ground3/Ground3-Bench/Ground3-Bench.json}
GT_FILE=${GT_FILE:-../datasets/Ground3/Ground3-Bench/Ground3-Bench-cocogt.json}
PYTHON_BIN=${PYTHON_BIN:-python}
IFS=',' read -ra GPU_ARR <<< "${GPUS:-0}"
N=${#GPU_ARR[@]}
# --modality routes each image to the OPT/SAR expert by its source; --text also runs text references.
COMMON_ARGS=(--model_ckpt "${CKPT}" --data_file "${DATA_FILE}" --gt_file "${GT_FILE}" --prompt_type bbox --modality --text)

mkdir -p "${SAVE_DIR}/logs"
pids=()
for i in "${!GPU_ARR[@]}"; do
    mkdir -p "${SAVE_DIR}/shard${i}"
    CUDA_VISIBLE_DEVICES="${GPU_ARR[$i]}" PYTHONPATH=. "${PYTHON_BIN}" -m lmmrotate.inference_reference_guided \
        "${COMMON_ARGS[@]}" --no_metrics --num_shards "${N}" --shard_id "${i}" \
        --save_dir "${SAVE_DIR}/shard${i}" > "${SAVE_DIR}/logs/shard${i}.log" 2>&1 &
    pids+=($!)
done
echo "Running ${N} shard(s); logs in ${SAVE_DIR}/logs"
for pid in "${pids[@]}"; do wait "${pid}"; done

# Merge per-shard predictions into one file per mode.
"${PYTHON_BIN}" - "${SAVE_DIR}" "${N}" <<'PYEOF'
import glob, json, os, sys
save_dir, n = sys.argv[1], int(sys.argv[2])
merged = {}
for i in range(n):
    for fp in glob.glob(os.path.join(save_dir, f"shard{i}", "*_results.json")):
        merged.setdefault(os.path.basename(fp), {}).update(json.load(open(fp)))
for name, preds in merged.items():
    json.dump(preds, open(os.path.join(save_dir, name), "w"))
    print(f"{name}: {len(preds)} samples")
PYEOF

# Metric pass: all samples are cached, so this runs on CPU without generation.
PYTHONPATH=. "${PYTHON_BIN}" -m lmmrotate.inference_reference_guided "${COMMON_ARGS[@]}" --save_dir "${SAVE_DIR}"
echo "Done. Results in ${SAVE_DIR}"
