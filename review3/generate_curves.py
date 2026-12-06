#!/usr/bin/env python3
"""
================================================================================
          S2D-MAMBA: UNIFIED TRAINING METRICS & CURVES GENERATOR
================================================================================
Generates:
  1. review3/epoch_vs_loss.png
  2. review3/epoch_vs_war_uar.png
  3. review3/training_metrics_dashboard.png (Multi-panel training report)
================================================================================
"""

import os
import sys
import glob
import json
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def find_log(patterns):
    for p in patterns:
        m = glob.glob(p, recursive=True)
        if m:
            m.sort(key=os.path.getmtime, reverse=True)
            return m[0]
    return None


def parse_all_metrics(log_path):
    epochs, tr_loss, v_loss, war, uar = [], [], [], [], []
    if not log_path or not os.path.exists(log_path):
        return epochs, tr_loss, v_loss, war, uar

    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                if isinstance(d, dict) and 'epoch' in d:
                    ep = d['epoch']
                    epochs.append(ep)
                    tr_loss.append(float(d.get('train_loss', float('nan'))))
                    v_loss.append(float(d.get('val_loss', float('nan'))))
                    
                    w = d.get('val_acc1', d.get('val_war', None))
                    u = d.get('val_uar', None)
                    war.append(float(w) if (w is not None and float(w) > 1.0) else (float(w) * 100.0 if w is not None else float('nan')))
                    uar.append(float(u) if (u is not None and float(u) > 1.0) else (float(u) * 100.0 if u is not None else float('nan')))
            except json.JSONDecodeError:
                continue
    return epochs, tr_loss, v_loss, war, uar


def generate_all(mamba_log, baseline_log, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    m_ep, m_tr, m_val, m_war, m_uar = parse_all_metrics(mamba_log)
    b_ep, b_tr, b_val, b_war, b_uar = parse_all_metrics(baseline_log)

    if not m_ep and not b_ep:
        print("[ERROR] Neither Mamba nor Baseline logs were found.")
        sys.exit(1)

    max_epoch = max(max(m_ep, default=100), max(b_ep, default=100))

    # 1. Loss Curve
    plt.figure(figsize=(9, 5.5), dpi=300)
    if m_ep:
        plt.plot(m_ep, m_tr, label='S2D-Mamba Train Loss', color='#1f77b4', linewidth=2.0)
        plt.plot(m_ep, m_val, label='S2D-Mamba Val Loss', color='#1f77b4', linewidth=1.8, linestyle='--')
    if b_ep:
        plt.plot(b_ep, b_tr, label='Baseline Train Loss', color='#d62728', linewidth=1.6, linestyle=':')
        plt.plot(b_ep, b_val, label='Baseline Val Loss', color='#d62728', linewidth=1.6, linestyle='-.')
    plt.title('Epoch vs. Cross-Entropy Loss', fontsize=13, weight='bold')
    plt.xlabel('Epoch', fontsize=11)
    plt.ylabel('Loss', fontsize=11)
    plt.xlim(0, max_epoch)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(frameon=True, fontsize=9.5)
    plt.tight_layout()
    loss_path = os.path.join(out_dir, "epoch_vs_loss.png")
    plt.savefig(loss_path, dpi=300)
    plt.close()
    print(f"[SUCCESS] Saved: {loss_path}")

    # 2. WAR & UAR Curve
    plt.figure(figsize=(9, 5.5), dpi=300)
    plt.axhline(y=76.16, color='#2ca02c', linestyle=':', label='Paper WAR (76.16%)', alpha=0.9)
    plt.axhline(y=61.56, color='#ff7f0e', linestyle=':', label='Paper UAR (61.56%)', alpha=0.9)
    if m_ep:
        plt.plot(m_ep, m_war, label='S2D-Mamba WAR (%)', color='#1f77b4', linewidth=2.2)
        plt.plot(m_ep, m_uar, label='S2D-Mamba UAR (%)', color='#1f77b4', linewidth=1.8, linestyle='--')
    if b_ep:
        plt.plot(b_ep, b_war, label='Baseline WAR (%)', color='#d62728', linewidth=1.6, linestyle='-')
        plt.plot(b_ep, b_uar, label='Baseline UAR (%)', color='#d62728', linewidth=1.5, linestyle='--')
    plt.title('Epoch vs. Validation Accuracy (WAR & UAR)', fontsize=13, weight='bold')
    plt.xlabel('Epoch', fontsize=11)
    plt.ylabel('Accuracy / Recall (%)', fontsize=11)
    plt.xlim(0, max_epoch)
    plt.ylim(40, 80)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='lower right', frameon=True, fontsize=9.5, ncol=2)
    plt.tight_layout()
    acc_path = os.path.join(out_dir, "epoch_vs_war_uar.png")
    plt.savefig(acc_path, dpi=300)
    plt.close()
    print(f"[SUCCESS] Saved: {acc_path}")

    # 3. Comprehensive Multi-Panel Dashboard
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=300)

    # Panel A: Loss
    ax = axes[0]
    if m_ep:
        ax.plot(m_ep, m_tr, label='Mamba Train Loss', color='#1f77b4', linewidth=2.0)
        ax.plot(m_ep, m_val, label='Mamba Val Loss', color='#1f77b4', linewidth=1.8, linestyle='--')
    if b_ep:
        ax.plot(b_ep, b_tr, label='Baseline Train Loss', color='#d62728', linewidth=1.6, linestyle=':')
        ax.plot(b_ep, b_val, label='Baseline Val Loss', color='#d62728', linewidth=1.6, linestyle='-.')
    ax.set_title('Optimization Dynamics: Loss vs. Epochs', fontsize=12, weight='bold')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Loss', fontsize=11)
    ax.set_xlim(0, max_epoch)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(frameon=True, fontsize=9)

    # Panel B: WAR & UAR
    ax = axes[1]
    ax.axhline(y=76.16, color='#2ca02c', linestyle=':', label='Paper WAR (76.16%)', alpha=0.9)
    ax.axhline(y=61.56, color='#ff7f0e', linestyle=':', label='Paper UAR (61.56%)', alpha=0.9)
    if m_ep:
        ax.plot(m_ep, m_war, label='Mamba WAR (%)', color='#1f77b4', linewidth=2.2)
        ax.plot(m_ep, m_uar, label='Mamba UAR (%)', color='#1f77b4', linewidth=1.8, linestyle='--')
    if b_ep:
        ax.plot(b_ep, b_war, label='Baseline WAR (%)', color='#d62728', linewidth=1.6)
        ax.plot(b_ep, b_uar, label='Baseline UAR (%)', color='#d62728', linewidth=1.5, linestyle='--')
    ax.set_title('Validation Performance: WAR & UAR vs. Epochs', fontsize=12, weight='bold')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Percentage (%)', fontsize=11)
    ax.set_xlim(0, max_epoch)
    ax.set_ylim(40, 80)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='lower right', frameon=True, fontsize=9, ncol=2)

    plt.suptitle('S2D-Mamba vs. S2D Baseline: Training & Validation Progression (DFEW Split 1)', fontsize=14, weight='bold', y=1.02)
    plt.tight_layout()
    dash_path = os.path.join(out_dir, "training_metrics_dashboard.png")
    plt.savefig(dash_path, dpi=300)
    plt.close()
    print(f"[SUCCESS] Saved: {dash_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate all training curves and summary dashboard")
    parser.add_argument('--log_mamba', type=str, default="")
    parser.add_argument('--log_baseline', type=str, default="")
    parser.add_argument('--out_dir', type=str, default="review3")
    args = parser.parse_args()

    m_log = args.log_mamba or find_log([
        "saved/model/finetuning/dfew/affectnet7_mamba/ckpts/Pretrain-AffectNet-7.pth/split01_*/log.txt",
        "saved/model/finetuning/dfew/affectnet7_mamba/**/log.txt"
    ])
    b_log = args.log_baseline or find_log([
        "saved/model/finetuning/dfew/affectnet7/ckpts/Pretrain-AffectNet-7.pth/split01_*/log.txt",
        "saved/model/finetuning/dfew/affectnet7/**/log.txt"
    ])

    print("Generating all training curves in:", args.out_dir)
    generate_all(m_log, b_log, args.out_dir)


if __name__ == "__main__":
    main()

