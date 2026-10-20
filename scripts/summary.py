# usage: python scripts/summary.py   -> one table of all DFEW splits vs README (w/o oversampling)
import os, re, json, glob
B = 'saved/model/finetuning/dfew/affectnet7/ckpts/Pretrain-AffectNet-7.pth'
PAPER = {1: (61.56, 76.16), 2: (59.93, 73.99), 3: (61.33, 76.41), 4: (62.75, 76.31), 5: (63.51, 77.27)}
print('%-6s %-9s %-11s | %-15s | %-15s | %-15s | %-13s' % ('split', 'epochs', 'best val', 'test LAST', 'test BEST', 'evaluate.py', 'paper'))
print('%-6s %-9s %-11s | %-15s | %-15s | %-15s | %-13s' % ('', 'done/100', 'acc@ep', 'UAR / WAR', 'UAR / WAR', 'UAR / WAR', 'UAR / WAR'))
print('-' * 100)
for s in range(1, 6):
    d = glob.glob('%s/split0%d_*' % (B, s))
    if not d:
        continue
    d = d[0]
    epochs, best, finals, ev = 0, None, [], None
    log = os.path.join(d, 'log.txt')
    if os.path.exists(log):
        for line in open(log, encoding='utf-8'):
            m = re.match(r'Final UAR: ([\d.]+)%, Final WAR: ([\d.]+)%', line)
            if m:
                finals.append((float(m.group(1)), float(m.group(2))))
                continue
            try:
                st = json.loads(line)
            except ValueError:
                continue
            if isinstance(st, dict) and 'epoch' in st:
                epochs = st['epoch'] + 1
                if 'val_acc1' in st and (best is None or st['val_acc1'] > best[0]):
                    best = (st['val_acc1'], st['epoch'])
    summ = os.path.join(d, 'evaluation_summary.txt')
    if os.path.exists(summ):
        txt = open(summ, encoding='utf-8').read()
        w = re.search(r'WAR \(Weighted Avg Recall\)\s*\|\s*([\d.]+)%', txt)
        u = re.search(r'UAR \(Unweighted Avg Recall\)\s*\|\s*([\d.]+)%', txt)
        if w and u:
            ev = (float(u.group(1)), float(w.group(1)))
    f = lambda x: '%5.2f / %5.2f' % x if x else '      -      '
    print('%-6s %-9s %-11s | %-15s | %-15s | %-15s | %-13s' % (
        s, '%d%s' % (epochs, ' DONE' if os.path.exists(os.path.join(d, 'DONE')) else ''),
        '%.2f@%d' % best if best else '-', f(finals[0] if finals else None),
        f(finals[1] if len(finals) > 1 else None), f(ev), f(PAPER[s])))
print('-' * 100)
print('paper DFEW average (w/o oversampling): UAR 61.82 / WAR 76.03')
print('test LAST/BEST = official test (2 segments x 2 crops) run automatically at the end of a finished split')
print('evaluate.py    = scripts/eval_dfew.sh on checkpoint-best.pth (works for unfinished splits too)')
