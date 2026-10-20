#!/usr/bin/env bash
# usage: bash scripts/eval_dfew.sh [split] [test|fast]
set -eo pipefail
cd "$(dirname "$0")/.."
source venv/bin/activate

SPLIT=${1:-1}
MODE=${2:-test}
DATA_PATH="data/DFEW/Clip/clip_224x224"
DIR="$(ls -d ./saved/model/finetuning/dfew/affectnet7/ckpts/Pretrain-AffectNet-7.pth/split0${SPLIT}_*)"
CKPT="${DIR}/checkpoint-best.pth"

echo "===== $(date) | eval split ${SPLIT} (${MODE}) | ${CKPT} =====" | tee -a "${DIR}/eval.out"
CUDA_VISIBLE_DEVICES=0 python -u evaluate.py \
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
