#!/usr/bin/env python3
"""
Evaluation script for S2D (Static to Dynamic) on DFEW dataset.
Tests the trained checkpoint on the DFEW test set and outputs
WAR, UAR, Per-Class Accuracies, Confusion Matrix, and compares directly
against the paper's reported results in README.md.
"""

import os
import sys
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, SequentialSampler
from timm.models import create_model
from sklearn.metrics import confusion_matrix, f1_score

# Repository imports
import model_finetuning
from landmark import Landmark
from datasets.datasets import build_dataset
from engine_for_finetuning import final_test, merge

# Emotion class mapping for DFEW (7 expressions)
DFEW_CLASSES = [
    'Happy',     # 0
    'Sad',       # 1
    'Neutral',   # 2
    'Angry',     # 3
    'Surprise',  # 4
    'Disgust',   # 5
    'Fear'       # 6
]

# Paper reported benchmark from README.md
README_BENCHMARK = {
    'DFEW01': {'UAR': 61.56, 'WAR': 76.16},
    'DFEW02': {'UAR': 59.93, 'WAR': 73.99},
    'DFEW03': {'UAR': 61.33, 'WAR': 76.41},
    'DFEW04': {'UAR': 62.75, 'WAR': 76.31},
    'DFEW05': {'UAR': 63.51, 'WAR': 77.27},
    'DFEW_AVG': {'UAR': 61.82, 'WAR': 76.03}
}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate S2D on DFEW dataset")
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='saved/model/finetuning/dfew/affectnet7/ckpts/Pretrain-AffectNet-7.pth/split01_eval_lr_1e-5_epoch_100_Augment_size224_sr1#tag#affectnet_pretrain/checkpoint-best.pth',
        help='Path to model checkpoint (.pth)'
    )
    parser.add_argument('--split', type=int, default=1, choices=[1, 2, 3, 4, 5], help='DFEW split number (1-5)')
    parser.add_argument('--data_path', type=str, default='data/DFEW/video_clips', help='Path to video clips directory')
    parser.add_argument('--train_label_path', type=str, default='', help='Path to train csv (needed by dataset builder)')
    parser.add_argument('--test_label_path', type=str, default='', help='Path to test csv')
    parser.add_argument('--output_dir', type=str, default='', help='Directory to save evaluation results')
    
    # Model parameters
    parser.add_argument('--model', default='s2d_base_patch16_224', type=str)
    parser.add_argument('--nb_classes', default=7, type=int)
    parser.add_argument('--input_size', default=224, type=int)
    parser.add_argument('--short_side_size', default=224, type=int)
    parser.add_argument('--num_frames', default=16, type=int)
    parser.add_argument('--sampling_rate', default=1, type=int)
    parser.add_argument('--scale_factor', default=0.25, type=float)
    parser.add_argument('--dropout_ratio', default=0.5, type=float)
    parser.add_argument('--backbone', default='MobileFaceNet', type=str)
    parser.add_argument('--finetune', default='', type=str)
    parser.add_argument('--num_segments', default=1, type=int)
    
    # Evaluation mode
    parser.add_argument(
        '--mode',
        type=str,
        default='test',
        choices=['test', 'fast'],
        help="'test': official multi-crop/multi-segment benchmark (2 segments x 2 crops); 'fast': single-crop 1-clip validation"
    )
    parser.add_argument('--test_num_segment', default=2, type=int, help='Number of temporal segments for test mode')
    parser.add_argument('--test_num_crop', default=2, type=int, help='Number of spatial crops for test mode')
    parser.add_argument('--batch_size', default=2, type=int, help='Inference batch size (2 is safe for 6GB VRAM)')
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--data_set', default='DFEW', type=str)
    parser.add_argument('--pin_mem', action='store_true', default=True)
    parser.add_argument('--save_feature', action='store_true', default=False)
    
    return parser.parse_args()


def load_model(args, device):
    print("=" * 70)
    print(f"Loading S2D Model: {args.model}")
    print(f"Landmark Backbone: {args.backbone}")
    print("=" * 70)

    model = create_model(
        args.model,
        pretrained=False,
        num_classes=args.nb_classes,
        adapter_scale=args.scale_factor,
        head_dropout_ratio=args.dropout_ratio,
        num_frames=args.num_frames * args.num_segments,
        in_chans_l=128 if not args.backbone.startswith('MobileNet') else 96
    )

    model2 = Landmark(args.backbone)

    # Load weights
    if not os.path.exists(args.checkpoint):
        # Fallback to checkpoint.pth if checkpoint-best.pth not found
        fallback = os.path.join(os.path.dirname(args.checkpoint), 'checkpoint.pth')
        if os.path.exists(fallback):
            print(f"Warning: {args.checkpoint} not found. Falling back to {fallback}")
            args.checkpoint = fallback
        else:
            raise FileNotFoundError(f"Checkpoint not found at: {args.checkpoint}")

    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    model_state = checkpoint['model'] if 'model' in checkpoint else checkpoint
    model.load_state_dict(model_state, strict=True)
    
    epoch_info = checkpoint.get('epoch', 'Unknown')
    print(f"Checkpoint loaded successfully! (Trained up to epoch: {epoch_info})")

    model.to(device)
    model2.to(device)
    model.eval()
    model2.eval()

    return model, model2, epoch_info


@torch.no_grad()
def evaluate_fast(data_loader, model, model2, device):
    """Fast single-view evaluation (1 clip per video, center cropped)."""
    print("\nRunning Fast Single-View Evaluation...")
    all_preds = []
    all_labels = []
    all_ids = []

    start_time = time.time()
    total_batches = len(data_loader)

    for i, batch in enumerate(data_loader):
        videos = batch[0].to(device, non_blocking=True)
        targets = batch[1].to(device, non_blocking=True)
        
        with torch.cuda.amp.autocast():
            landmarks = model2(videos)
            outputs, _ = model(videos, landmarks)
            
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        labels = targets.cpu().numpy()

        all_preds.extend(preds)
        all_labels.extend(labels)

        if (i + 1) % 50 == 0 or (i + 1) == total_batches:
            elapsed = time.time() - start_time
            print(f"Batch [{i+1}/{total_batches}] | Elapsed: {elapsed:.1f}s")

    pred_dict = {
        'id': list(range(len(all_preds))),
        'pred': all_preds,
        'label': all_labels
    }
    return pred_dict


def evaluate_official_test(args, dataset_test, model, model2, device):
    """Official multi-view evaluation (multi-segment + multi-crop) as in paper."""
    print(f"\nRunning Official Benchmark Evaluation (segments={args.test_num_segment}, crops={args.test_num_crop})...")
    
    sampler_test = SequentialSampler(dataset_test)
    data_loader_test = DataLoader(
        dataset_test,
        sampler=sampler_test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    preds_file = os.path.join(args.output_dir, '0.txt')
    final_test(data_loader_test, model, model2, device, preds_file, save_feature=args.save_feature)
    
    # Merge multi-crop & multi-segment predictions per video
    top1, top5, pred_dict = merge(args.output_dir, num_tasks=1, args=args)
    return pred_dict, top1, top5


def print_and_save_report(pred_dict, epoch_info, args):
    preds = np.array(pred_dict['pred'])
    labels = np.array(pred_dict['label'])
    total_samples = len(preds)

    # 1. Confusion Matrix
    conf_mat = confusion_matrix(y_true=labels, y_pred=preds, labels=list(range(args.nb_classes)))
    
    # 2. Per-class Accuracy
    per_class_total = conf_mat.sum(axis=1)
    per_class_correct = conf_mat.diagonal()
    per_class_acc = np.divide(
        per_class_correct, 
        per_class_total, 
        out=np.zeros_like(per_class_correct, dtype=float), 
        where=per_class_total != 0
    )

    # 3. Overall Metrics
    war = (conf_mat.trace() / conf_mat.sum()) * 100.0   # Weighted Average Recall (Overall Acc)
    uar = np.mean(per_class_acc) * 100.0                 # Unweighted Average Recall (Balanced Acc)
    weighted_f1 = f1_score(y_true=labels, y_pred=preds, average='weighted')
    macro_f1 = f1_score(y_true=labels, y_pred=preds, average='macro')
    micro_f1 = f1_score(y_true=labels, y_pred=preds, average='micro')

    # Benchmark comparison from README
    split_key = f'DFEW0{args.split}'
    bench = README_BENCHMARK.get(split_key, {'UAR': 61.56, 'WAR': 76.16})
    diff_war = war - bench['WAR']
    diff_uar = uar - bench['UAR']

    # Build Report
    lines = []
    lines.append("=" * 80)
    lines.append(f"                 S2D EVALUATION REPORT — DFEW SPLIT {args.split}")
    lines.append("=" * 80)
    lines.append(f"Checkpoint Path    : {args.checkpoint}")
    lines.append(f"Trained Epoch      : {epoch_info} (Remaining: {100 - (int(epoch_info) + 1 if str(epoch_info).isdigit() else 0)} epochs)")
    lines.append(f"Evaluation Mode    : {'Official Benchmark (Multi-View)' if args.mode == 'test' else 'Fast (Single-View)'}")
    lines.append(f"Total Test Videos  : {total_samples}")
    lines.append("-" * 80)
    lines.append("                   COMPARISON WITH PAPER BENCHMARK (README.md)")
    lines.append("-" * 80)
    lines.append(f"{'Metric':<25} | {'Current Model':<16} | {'Paper Target':<16} | {'Gap / Progress':<15}")
    lines.append("-" * 80)
    lines.append(f"{'WAR (Weighted Avg Recall)':<25} | {war:>14.2f}% | {bench['WAR']:>14.2f}% | {diff_war:>+13.2f}%")
    lines.append(f"{'UAR (Unweighted Avg Recall)':<25} | {uar:>14.2f}% | {bench['UAR']:>14.2f}% | {diff_uar:>+13.2f}%")
    lines.append(f"{'Macro F1 Score':<25} | {macro_f1:>15.4f} | {'--':>15} | {'--':>14}")
    lines.append(f"{'Weighted F1 Score':<25} | {weighted_f1:>15.4f} | {'--':>15} | {'--':>14}")
    lines.append("-" * 80)
    lines.append("                   PER-CLASS EXPRESSION ACCURACY")
    lines.append("-" * 80)
    lines.append(f"{'Class ID':<8} | {'Emotion':<12} | {'Correct':<9} | {'Total':<9} | {'Accuracy':<12}")
    lines.append("-" * 80)
    for idx, name in enumerate(DFEW_CLASSES):
        corr = int(per_class_correct[idx])
        tot = int(per_class_total[idx])
        acc = per_class_acc[idx] * 100.0
        lines.append(f"{idx:<8} | {name:<12} | {corr:<9} | {tot:<9} | {acc:>10.2f}%")
    lines.append("-" * 80)
    lines.append("                   CONFUSION MATRIX (Row: True, Col: Pred)")
    lines.append("-" * 80)
    
    header_emotions = " ".join([f"{name[:4]:>6}" for name in DFEW_CLASSES])
    lines.append(f"{'':<12} {header_emotions}")
    for idx, row in enumerate(conf_mat):
        row_str = " ".join([f"{val:>6d}" for val in row])
        lines.append(f"{DFEW_CLASSES[idx]:<12} {row_str}")
    lines.append("=" * 80)

    report_text = "\n".join(lines)
    print("\n" + report_text + "\n")

    # Save outputs
    report_file = os.path.join(args.output_dir, 'evaluation_summary.txt')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"Saved evaluation report to: {report_file}")

    pred_csv_file = os.path.join(args.output_dir, 'predictions.csv')
    df = pd.DataFrame(pred_dict)
    if 'pred' in df.columns:
        df['pred_emotion'] = df['pred'].apply(lambda x: DFEW_CLASSES[x] if 0 <= x < 7 else 'Unknown')
    if 'label' in df.columns:
        df['label_emotion'] = df['label'].apply(lambda x: DFEW_CLASSES[x] if 0 <= x < 7 else 'Unknown')
    df.to_csv(pred_csv_file, index=False)
    print(f"Saved detailed predictions to: {pred_csv_file}")


def main():
    args = parse_args()
    
    # Auto-resolve paths if not provided
    if not args.train_label_path:
        args.train_label_path = f"data/DFEW/EmoLabel_DataSplit/train(single-labeled)/train_set_{args.split}.csv"
    if not args.test_label_path:
        args.test_label_path = f"data/DFEW/EmoLabel_DataSplit/test(single-labeled)/test_set_{args.split}.csv"
    if not args.output_dir:
        args.output_dir = os.path.dirname(args.checkpoint)

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # Load model and weights
    model, model2, epoch_info = load_model(args, device)

    # Build dataset
    print(f"\nBuilding DFEW Dataset (Split {args.split})...")
    if args.mode == 'fast':
        # Fast mode: validation loader (single center crop)
        dataset_val, _ = build_dataset(is_train=False, test_mode=False, args=args)
        data_loader = DataLoader(
            dataset_val,
            sampler=SequentialSampler(dataset_val),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False
        )
        pred_dict = evaluate_fast(data_loader, model, model2, device)
    else:
        # Benchmark mode: test loader (multi-segment, multi-crop)
        dataset_test, _ = build_dataset(is_train=False, test_mode=True, args=args)
        pred_dict, top1, top5 = evaluate_official_test(args, dataset_test, model, model2, device)

    # Print and save formatted evaluation metrics
    print_and_save_report(pred_dict, epoch_info, args)


if __name__ == '__main__':
    main()
