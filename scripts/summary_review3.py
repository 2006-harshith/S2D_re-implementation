import os, glob, json, re

PAPER = {1: (61.56, 76.16), 2: (59.93, 73.99), 3: (61.33, 76.41), 4: (62.75, 76.31), 5: (63.51, 77.27)}

def get_stats(base_path, split=1):
    dirs = glob.glob(f"{base_path}/split0{split}_*")
    if not dirs:
        return None
    d = dirs[0]
    epochs, best_val, ev = 0, None, None
    log = os.path.join(d, 'log.txt')
    if os.path.exists(log):
        for line in open(log, encoding='utf-8'):
            try:
                st = json.loads(line)
                if isinstance(st, dict) and 'epoch' in st:
                    epochs = st['epoch'] + 1
                    val = st.get('val_acc1', 0)
                    if best_val is None or val > best_val[0]:
                        best_val = (val, st['epoch'])
            except:
                pass
    summ = os.path.join(d, 'evaluation_summary.txt')
    if os.path.exists(summ):
        txt = open(summ, encoding='utf-8').read()
        w = re.search(r'WAR \(Weighted Avg Recall\)\s*\|\s*([\d.]+)%', txt)
        u = re.search(r'UAR \(Unweighted Avg Recall\)\s*\|\s*([\d.]+)%', txt)
        f1_m = re.search(r'Macro F1 Score\s*\|\s*([\d.]+)', txt)
        f1_w = re.search(r'Weighted F1 Score\s*\|\s*([\d.]+)', txt)
        ev = {
            'WAR': float(w.group(1)) if w else None,
            'UAR': float(u.group(1)) if u else None,
            'F1_macro': float(f1_m.group(1)) if f1_m else None,
            'F1_weight': float(f1_w.group(1)) if f1_w else None
        }
    return {'epochs': epochs, 'best_val': best_val, 'eval': ev, 'dir': d}

b_base = "saved/model/finetuning/dfew/affectnet7/ckpts/Pretrain-AffectNet-7.pth"
b_mamba = "saved/model/finetuning/dfew/affectnet7_mamba/ckpts/Pretrain-AffectNet-7.pth"

res_base = get_stats(b_base, 1)
res_mamba = get_stats(b_mamba, 1)

print("\n" + "=" * 90)
print("            REVIEW 3: S2D-MAMBA vs BASELINE vs PAPER BENCHMARK (DFEW SPLIT 1)")
print("=" * 90)
print(f"{'Model Architecture':<30} | {'Epochs':<8} | {'Best Val%':<12} | {'Test WAR%':<10} | {'Test UAR%':<10} | {'Macro F1':<8}")
print("-" * 90)

# 1. Paper
p_uar, p_war = PAPER[1]
print(f"{'Paper Target (README.md)':<30} | {'100':<8} | {'--':<12} | {p_war:>9.2f}% | {p_uar:>9.2f}% | {'--':<8}")

# 2. Baseline
if res_base:
    b_ep = f"{res_base['epochs']}/100"
    b_val = f"{res_base['best_val'][0]:.2f}% (ep {res_base['best_val'][1]})" if res_base['best_val'] else "--"
    b_war = f"{res_base['eval']['WAR']:.2f}%" if res_base['eval'] and res_base['eval']['WAR'] else "--"
    b_uar = f"{res_base['eval']['UAR']:.2f}%" if res_base['eval'] and res_base['eval']['UAR'] else "--"
    b_f1 = f"{res_base['eval']['F1_macro']:.4f}" if res_base['eval'] and res_base['eval']['F1_macro'] else "--"
    print(f"{'Original S2D Baseline':<30} | {b_ep:<8} | {b_val:<12} | {b_war:>10} | {b_uar:>10} | {b_f1:>8}")

# 3. S2D-Mamba
if res_mamba:
    m_ep = f"{res_mamba['epochs']}/100"
    m_val = f"{res_mamba['best_val'][0]:.2f}% (ep {res_mamba['best_val'][1]})" if res_mamba['best_val'] else "--"
    m_war = f"{res_mamba['eval']['WAR']:.2f}%" if res_mamba['eval'] and res_mamba['eval']['WAR'] else "--"
    m_uar = f"{res_mamba['eval']['UAR']:.2f}%" if res_mamba['eval'] and res_mamba['eval']['UAR'] else "--"
    m_f1 = f"{res_mamba['eval']['F1_macro']:.4f}" if res_mamba['eval'] and res_mamba['eval']['F1_macro'] else "--"
    print(f"{'Our S2D-Mamba (Novel SSM)':<30} | {m_ep:<8} | {m_val:<12} | {m_war:>10} | {m_uar:>10} | {m_f1:>8}")

print("=" * 90)
