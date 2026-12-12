import os
# Small 1D-CNN over raw AIS ping sequences (clean-room, MIT). Same folds as the GBM for blending.
import numpy as np, pandas as pd, torch, torch.nn as nn, sys, json, time
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from evaluator import LABELS, macro_f1
R = os.environ.get('H4H_ROOT', '/workspace/hack4hack-r2'); torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 2); torch.manual_seed(0)
name = sys.argv[1]; EPOCHS = 10
tr = pd.read_parquet(f'{R}/feats/train.parquet', columns=['n'])
y = pd.read_csv(f'{R}/data/train_labels.csv').set_index('ship_id').label.reindex(tr.index)
yi = y.map({l: i for i, l in enumerate(LABELS)}).values
cl = np.mean([np.load(f'{R}/oof/{m}.npy') for m in ['F4_clean05', 'F6_clean10', 'F7_clean05_s1']], 0)
keep = cl[np.arange(len(yi)), yi] >= 0.05
ld = lambda s: (np.load(f'{R}/seq/{s}_X.npy', mmap_mode='r'), np.load(f'{R}/seq/{s}_M.npy'))
S1, S2, S3, TE = ld('train_sim1'), ld('train_sim2'), ld('train_sim3'), ld('test')
cnt = np.bincount(yi, minlength=18); cw = torch.tensor((cnt.max()/cnt)**0.5, dtype=torch.float32)

class Net(nn.Module):
    def __init__(s, c=27, h=96):
        super().__init__()
        s.f = nn.Sequential(nn.Conv1d(c, h, 5, padding=2), nn.GELU(), nn.BatchNorm1d(h),
                            nn.Conv1d(h, h, 5, padding=4, dilation=2), nn.GELU(), nn.BatchNorm1d(h),
                            nn.Conv1d(h, h, 5, padding=8, dilation=4), nn.GELU(), nn.BatchNorm1d(h),
                            nn.Conv1d(h, h, 3, padding=8, dilation=8), nn.GELU(), nn.BatchNorm1d(h))
        s.o = nn.Sequential(nn.Dropout(0.3), nn.Linear(3*h, 128), nn.GELU(), nn.Linear(128, 18))
    def forward(s, x, m):
        z = s.f(x.transpose(1, 2)); m = m[:, None, :].float()
        mean = (z*m).sum(2)/m.sum(2).clamp(min=1); mx = (z - 1e4*(1-m)).max(2).values
        std = (((z-mean[..., None])**2)*m).sum(2).div(m.sum(2).clamp(min=1)).add(1e-6).sqrt()
        return s.o(torch.cat([mean, mx, std], 1))

def predict(net, S, idx):
    net.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(idx), 1024):
            j = idx[b:b+1024]; out.append(torch.softmax(net(torch.tensor(S[0][j], dtype=torch.float32), torch.tensor(S[1][j])), 1).numpy())
    return np.concatenate(out)

oof = np.zeros((len(y), 18)); pt = np.zeros((len(TE[1]), 18)); t0 = time.time()
skf = StratifiedKFold(5, shuffle=True, random_state=0)
for k, (ia, ib) in enumerate(skf.split(np.zeros(len(y)), y)):
    ia = ia[keep[ia]]; net = Net(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS*(len(ia)//256+1))
    lossf = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.1)
    for ep in range(EPOCHS):
        tl = 0.0; net.train(); S = S1 if ep % 2 == 0 else S2; perm = np.random.default_rng(ep+10*k).permutation(ia)
        for b in range(0, len(perm), 256):
            j = np.sort(perm[b:b+256]); x = torch.tensor(S[0][j], dtype=torch.float32); m = torch.tensor(S[1][j])
            loss = lossf(net(x, m), torch.tensor(yi[j])); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); tl += loss.item()
        print('ep', k, ep, round(tl, 2), flush=True)
    oof[ib] = predict(net, S3, ib); pt += predict(net, TE, np.arange(len(TE[1])))/5
    print(k, round(macro_f1(y.iloc[ib], np.array(LABELS)[oof[ib].argmax(1)]), 4), round(time.time()-t0), flush=True)
f1 = macro_f1(y, np.array(LABELS)[oof.argmax(1)])
np.save(f'{R}/oof/{name}.npy', oof); np.save(f'{R}/oof/{name}_test.npy', pt)
r = dict(name=name, cv_f1=round(f1, 4), secs=round(time.time()-t0)); print(json.dumps(r))
open(f'{R}/results.jsonl', 'a').write(json.dumps(r)+'\n')
