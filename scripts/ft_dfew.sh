server=164
pretrain_dataset='affectnet7'
pretrain_server=3090
finetune_dataset='dfew'
num_labels=7
ckpts=(ckpts/Pretrain-AffectNet-7.pth)
input_size=224
sr=1
model="affectnet_pretrain"
model_dir="${model}_server${pretrain_server}"

set -eo pipefail
source "$(dirname "$0")/../venv/bin/activate"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

lr=1e-5
epochs=100

# per-GPU batch; effective batch = (#GPUs in device) * BATCH_SIZE * UPDATE_FREQ
BATCH_SIZE=4
UPDATE_FREQ=2
device=0

# clips come from the outside dataset via the symlink data/DFEW/Clip -> ~/datasets/DFEW/Clip
DATA_PATH="data/DFEW/Clip/clip_224x224"

splits=(1 2 3 4 5)
for ckpt in "${ckpts[@]}";
do
for split in "${splits[@]}";
do
    tag="${nf}#affectnet_pretrain"

    OUTPUT_DIR="./saved/model/finetuning/${finetune_dataset}/${pretrain_dataset}/${ckpt}/split0${split}_eval_lr_${lr}_epoch_${epochs}_${augment}Augment_size${input_size}_sr${sr}#tag${tag}"
    if [ -f "$OUTPUT_DIR/DONE" ]; then
        echo "split ${split} already finished, skipping"
        continue
    fi
    mkdir -p "$OUTPUT_DIR"
    cp "$(realpath -- "$0")" "$OUTPUT_DIR/"
    TRAIN_LABEL="data/DFEW/EmoLabel_DataSplit/train(single-labeled)/train_set_${split}.csv"
    TEST_LABEL="data/DFEW/EmoLabel_DataSplit/test(single-labeled)/test_set_${split}.csv"

    MODEL_PATH="${ckpt}"
    echo "===== $(date) | split ${split} | data ${DATA_PATH} | batch ${BATCH_SIZE}x${UPDATE_FREQ} | gpu ${device} =====" | tee -a "${OUTPUT_DIR}/nohup.out"
    CUDA_VISIBLE_DEVICES=$device python -u \
        run_class_finetuning.py \
        --model s2d_base_patch16_224 \
        --data_set DFEW \
        --nb_classes ${num_labels} \
        --data_path ${DATA_PATH} \
        --train_label_path ${TRAIN_LABEL} \
        --test_label_path ${TEST_LABEL} \
        --finetune ${MODEL_PATH} \
        --log_dir ${OUTPUT_DIR} \
        --output_dir ${OUTPUT_DIR} \
        --batch_size ${BATCH_SIZE} \
        --update_freq ${UPDATE_FREQ} \
        --num_sample 1 \
        --input_size ${input_size} \
        --short_side_size ${input_size} \
        --save_ckpt_freq 1000 \
        --num_frames 16 \
        --sampling_rate ${sr} \
        --opt adamw \
        --lr ${lr} \
        --opt_betas 0.9 0.999 \
        --weight_decay 0.05 \
        --epochs ${epochs} \
        --dist_eval \
        --test_num_segment 2 \
        --test_num_crop 2 \
        --num_workers 8 \
        --K 2 \
        --qs 16 \
        --sdl_update_freq 40 \
        2>&1 | tee -a "${OUTPUT_DIR}/nohup.out"
    touch "$OUTPUT_DIR/DONE"
done
done
echo 'done!'
