#!/usr/bin/env python3
import os, sys, glob, json, argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def find_log_file(pattern_list):
    for pattern in pattern_list:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            matches.sort(key=os.path.getmtime, reverse=True)
            return matches[0]
    return None

def parse_accuracy_log(log_path):
    epochs, wars, uars = [], [], []
    if not os.path.exists(log_path):
        return epochs, wars, uars
    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                if isinstance(data, dict) and 'epoch' in data:
                    ep = data['epoch']
                    war_val = data.get('val_acc1', data.get('val_war', None))
                    uar_val = data.get('val_uar', None)
                    if war_val is not None and uar_val is not None:
                        epochs.append(ep)
                        war_pct = float(war_val) if float(war_val) > 1.0 else float(war_val) * 100.0
                        uar_pct = float(uar_val) if float(uar_val) > 1.0 else float(uar_val) * 100.0
                        wars.append(war_pct)
                        uars.append(uar_pct)
            except json.JSONDecodeError:
                continue
    return epochs, wars, uars

def plot_war_uar(mamba_log, baseline_log, output_path):
    m_ep, m_war, m_uar = parse_accuracy_log(mamba_log) if mamba_log else ([], [], [])
    b_ep, b_war, b_uar = parse_accuracy_log(baseline_log) if baseline_log else ([], [], [])
    if not m_ep and not b_ep:
        print("[ERROR] No validation accuracy records found in logs.")
        sys.exit(1)

    plt.figure(figsize=(11, 6.5), dpi=300)
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    plt.axhline(y=76.16, color='#2ca02c', linestyle=':', linewidth=1.5, label='Paper Target WAR (76.16%)', alpha=0.9)
    plt.axhline(y=61.56, color='#ff7f0e', linestyle=':', linewidth=1.5, label='Paper Target UAR (61.56%)', alpha=0.9)

    if m_ep:
        plt.plot(m_ep, m_war, label='S2D-Mamba WAR (%)', color='#1f77b4', linewidth=2.4)
        plt.plot(m_ep, m_uar, label='S2D-Mamba UAR (%)', color='#1f77b4', linewidth=2.0, linestyle='--')
        best_m_war_idx = m_war.index(max(m_war))
        plt.scatter(m_ep[best_m_war_idx], m_war[best_m_war_idx], color='#1f77b4', s=70, zorder=6)
        plt.annotate(f'Peak WAR: {m_war[best_m_war_idx]:.2f}% (ep {m_ep[best_m_war_idx]})',
                     xy=(m_ep[best_m_war_idx], m_war[best_m_war_idx]),
                     xytext=(m_ep[best_m_war_idx] - 18, m_war[best_m_war_idx] + 1.4),
                     fontsize=9, weight='bold', color='#1f77b4',
                     arrowprops=dict(facecolor='#1f77b4', shrink=0.08, width=1, headwidth=5))

    if b_ep:
        plt.plot(b_ep, b_war, label='Baseline WAR (%)', color='#d62728', linewidth=1.8, linestyle='-', alpha=0.8)
        plt.plot(b_ep, b_uar, label='Baseline UAR (%)', color='#d62728', linewidth=1.6, linestyle='--', alpha=0.8)
        best_b_war_idx = b_war.index(max(b_war))
        plt.scatter(b_ep[best_b_war_idx], b_war[best_b_war_idx], color='#d62728', s=70, zorder=6)
        plt.annotate(f'Baseline Peak: {b_war[best_b_war_idx]:.2f}% (ep {b_ep[best_b_war_idx]})',
                     xy=(b_ep[best_b_war_idx], b_war[best_b_war_idx]),
                     xytext=(b_ep[best_b_war_idx] - 22, b_war[best_b_war_idx] - 2.8),
                     fontsize=9, weight='bold', color='#d62728',
                     arrowprops=dict(facecolor='#d62728', shrink=0.08, width=1, headwidth=5))

    plt.title('Validation Accuracy (WAR & UAR) vs. Epochs (DFEW Split 1)', fontsize=14, pad=12, weight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Recall / Accuracy (%)', fontsize=12)
    plt.xlim(0, max(max(m_ep, default=100), max(b_ep, default=100)))
    plt.ylim(40, 80)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='lower right', frameon=True, fontsize=10, ncol=2)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[SUCCESS] Accuracy curve saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log_mamba', type=str, default="")
    parser.add_argument('--log_baseline', type=str, default="")
    parser.add_argument('--output', '-o', type=str, default="review3/epoch_vs_war_uar.png")
    args = parser.parse_args()

    m_log = args.log_mamba or find_log_file([
        "saved/model/finetuning/dfew/affectnet7_mamba/ckpts/Pretrain-AffectNet-7.pth/split01_*/log.txt",
        "saved/model/finetuning/dfew/affectnet7_mamba/**/log.txt"
    ])
    b_log = args.log_baseline or find_log_file([
        "saved/model/finetuning/dfew/affectnet7/ckpts/Pretrain-AffectNet-7.pth/split01_*/log.txt",
        "saved/model/finetuning/dfew/affectnet7/**/log.txt"
    ])
    plot_war_uar(m_log, b_log, args.output)

if __name__ == "__main__":
    main()
