import os, sys, json, glob
split = sys.argv[1] if len(sys.argv) > 1 else '1'
dirs = glob.glob('saved/model/finetuning/dfew/affectnet7_mamba/ckpts/Pretrain-AffectNet-7.pth/split0%s_*' % split)
if not dirs:
    sys.exit('No Mamba output folder for split %s yet' % split)
log = os.path.join(dirs[0], 'log.txt')
print("S2D-MAMBA TRAINING PROGRESS:")
print(dirs[0])
if not os.path.exists(log):
    sys.exit('log.txt not found')
print('%5s | %10s | %9s | %8s | %8s | %8s' % ('Epoch', 'Train Loss', 'Val Acc%', 'WAR%', 'UAR%', 'Val Loss'))
print('-' * 65)
best = None
for line in open(log, encoding='utf-8'):
    try:
        s = json.loads(line)
        if isinstance(s, dict) and 'epoch' in s:
            print('%5d | %10.4f | %9.2f | %8.2f | %8.2f | %8.4f' % (
                s['epoch'], s['train_loss'], s.get('val_acc1', 0),
                s.get('val_war', 0) * 100, s.get('val_uar', 0) * 100, s.get('val_loss', 0)
            ))
            if 'val_acc1' in s and (best is None or s['val_acc1'] > best[1]):
                best = (s['epoch'], s['val_acc1'])
    except:
        pass
if best:
    print('-' * 65)
    print('>>> Best Validation Accuracy: %.2f%% at Epoch %d' % (best[1], best[0]))
