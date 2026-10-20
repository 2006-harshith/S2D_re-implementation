# usage: python scripts/check_dfew.py <clips_dir>
import os, sys, glob
import pandas as pd
from PIL import Image

root = sys.argv[1]
print('clips dir :', root, '->', os.path.realpath(root))
missing, empty, nframes = [], [], []
for kind, sub in [('train', 'train(single-labeled)/train_set_%d.csv'), ('test', 'test(single-labeled)/test_set_%d.csv')]:
    for k in range(1, 6):
        csv = os.path.join('data/DFEW/EmoLabel_DataSplit', sub % k)
        df = pd.read_csv(csv, dtype={0: str})
        for vid in df.iloc[:, 0]:
            frames = glob.glob(os.path.join(root, vid, '*.jpg'))
            if not os.path.isdir(os.path.join(root, vid)):
                missing.append(vid)
            elif not frames:
                empty.append(vid)
            else:
                nframes.append(len(frames))
        print('%-5s split %d: %d videos listed' % (kind, k, len(df)))
missing, empty = sorted(set(missing)), sorted(set(empty))
print('missing folders:', len(missing), missing[:10])
print('folders without .jpg:', len(empty), empty[:10])
if nframes:
    print('frames per video: min %d, max %d' % (min(nframes), max(nframes)))
    first = sorted(glob.glob(os.path.join(root, '00001', '*.jpg')) or glob.glob(os.path.join(root, '*', '*.jpg')))[0]
    print('sample frame:', first, Image.open(first).size)
print('RESULT:', 'OK' if not missing and not empty else 'PROBLEM')
