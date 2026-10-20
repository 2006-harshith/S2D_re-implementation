# usage: python scripts/progress.py [split]   (default split 1)
import os, sys, json, glob
split = sys.argv[1] if len(sys.argv) > 1 else '1'
dirs = glob.glob('saved/model/finetuning/dfew/affectnet7/ckpts/Pretrain-AffectNet-7.pth/split0%s_*' % split)
if not dirs:
    sys.exit('no output folder for split %s yet' % split)
log = os.path.join(dirs[0], 'log.txt')
print(dirs[0])
if not os.path.exists(log):
    sys.exit('log.txt not written yet (first epoch still running) - watch nohup.out instead')
print('%5s %10s %8s %8s %8s %8s' % ('epoch', 'train_loss', 'val_acc', 'WAR%', 'UAR%', 'val_loss'))
best = None
for line in open(log, encoding='utf-8'):
    try:
        s = json.loads(line)
    except ValueError:
        if line.startswith('Final'):
            print(line.rstrip())
        continue
    if isinstance(s, dict) and 'epoch' in s:
        print('%5d %10.4f %8.2f %8.2f %8.2f %8.4f' % (s['epoch'], s['train_loss'], s.get('val_acc1', 0),
              s.get('val_war', 0) * 100, s.get('val_uar', 0) * 100, s.get('val_loss', 0)))
        if 'val_acc1' in s and (best is None or s['val_acc1'] > best[1]):
            best = (s['epoch'], s['val_acc1'])
if best:
    print('best val_acc so far: %.2f%% at epoch %d' % (best[1], best[0]))
