#!/usr/bin/env bash
# Usage: bash scripts/eval_dfew_mamba.sh [split] [test|fast]
set -eo pipefail
cd "$(dirname "$0")/.."
source venv/bin/activate 2>/dev/null || source .venv/bin/activate 2>/dev/null || true

SPLIT=${1:-1}
MODE=${2:-test}
DATA_PATH="data/DFEW/video_clips"
DIR="$(ls -d ./saved/model/finetuning/dfew/affectnet7_mamba/ckpts/Pretrain-AffectNet-7.pth/split0${SPLIT}_*)"
CKPT="${DIR}/checkpoint-best.pth"

if [ ! -f "$CKPT" ]; then
    CKPT="${DIR}/checkpoint.pth"
fi

echo "=========================================================="
echo " Evaluating S2D-Mamba on DFEW Split: ${SPLIT} (Mode: ${MODE})"
echo " Checkpoint: ${CKPT}"
echo "=========================================================="

CUDA_VISIBLE_DEVICES=0 python -u evaluate.py \
    --model s2d_mamba_base_patch16_224 \
    --checkpoint "${CKPT}" \
    --split "${SPLIT}" \
    --mode "${MODE}" \
    --data_path "${DATA_PATH}" \
    --batch_size 2 \
    --test_num_segment 2 \
    --test_num_crop 2 \
    --num_workers 4 \
    --device cuda \
    2>&1 | tee -a "${DIR}/eval.out"
