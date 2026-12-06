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

def parse_log(log_path):
    epochs, train_losses, val_losses = [], [], []
    if not os.path.exists(log_path):
        return epochs, train_losses, val_losses
    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                if isinstance(data, dict) and 'epoch' in data:
                    ep = data['epoch']
                    tr_loss = data.get('train_loss', None)
                    v_loss = data.get('val_loss', None)
                    if tr_loss is not None:
                        epochs.append(ep)
                        train_losses.append(float(tr_loss))
                        val_losses.append(float(v_loss) if v_loss is not None else float('nan'))
            except json.JSONDecodeError:
                continue
    return epochs, train_losses, val_losses

def plot_loss(mamba_log, baseline_log, output_path):
    m_ep, m_tr, m_val = parse_log(mamba_log) if mamba_log else ([], [], [])
    b_ep, b_tr, b_val = parse_log(baseline_log) if baseline_log else ([], [], [])
    if not m_ep and not b_ep:
        print("[ERROR] No valid loss records found in provided log files.")
        sys.exit(1)

    plt.figure(figsize=(10, 6), dpi=300)
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    if m_ep:
        plt.plot(m_ep, m_tr, label='S2D-Mamba Train Loss', color='#1f77b4', linewidth=2.2, linestyle='-')
        valid_val = [(e, v) for e, v in zip(m_ep, m_val) if not (v != v)]
        if valid_val:
            ve, vv = zip(*valid_val)
            plt.plot(ve, vv, label='S2D-Mamba Val Loss', color='#1f77b4', linewidth=2.0, linestyle='--')
            min_idx = vv.index(min(vv))
            plt.scatter(ve[min_idx], vv[min_idx], color='#1f77b4', s=60, zorder=5)
            plt.annotate(f'Min Val: {vv[min_idx]:.4f} (ep {ve[min_idx]})',
                         xy=(ve[min_idx], vv[min_idx]), xytext=(ve[min_idx] + 2, vv[min_idx] + 0.05),
                         fontsize=9, weight='bold',
                         arrowprops=dict(facecolor='#1f77b4', shrink=0.08, width=1, headwidth=5))

    if b_ep:
        plt.plot(b_ep, b_tr, label='Baseline Train Loss', color='#d62728', linewidth=1.8, linestyle=':', alpha=0.85)
        valid_val_b = [(e, v) for e, v in zip(b_ep, b_val) if not (v != v)]
        if valid_val_b:
            ve_b, vv_b = zip(*valid_val_b)
            plt.plot(ve_b, vv_b, label='Baseline Val Loss', color='#d62728', linewidth=1.8, linestyle='-.', alpha=0.85)

    plt.title('Training and Validation Loss vs. Epochs (DFEW Split 1)', fontsize=14, pad=12, weight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Cross-Entropy Loss', fontsize=12)
    plt.xlim(0, max(max(m_ep, default=100), max(b_ep, default=100)))
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='upper right', frameon=True, fontsize=10)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[SUCCESS] Loss curve saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log_mamba', type=str, default="")
    parser.add_argument('--log_baseline', type=str, default="")
    parser.add_argument('--output', '-o', type=str, default="review3/epoch_vs_loss.png")
    args = parser.parse_args()

    m_log = args.log_mamba or find_log_file([
        "saved/model/finetuning/dfew/affectnet7_mamba/ckpts/Pretrain-AffectNet-7.pth/split01_*/log.txt",
        "saved/model/finetuning/dfew/affectnet7_mamba/**/log.txt"
    ])
    b_log = args.log_baseline or find_log_file([
        "saved/model/finetuning/dfew/affectnet7/ckpts/Pretrain-AffectNet-7.pth/split01_*/log.txt",
        "saved/model/finetuning/dfew/affectnet7/**/log.txt"
    ])
    plot_loss(m_log, b_log, args.output)

if __name__ == "__main__":
    main()
